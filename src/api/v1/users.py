import json
import flask
from flask import request

from common_utils import return_response, base64_to_embedding, validate_embedding
from global_variables import global_variables
from obj.qdrant import (
    insert_vector, delete_vectors, retrieve_vectors, has_collection
)
from dto.request import RegisterUserRequest, DeleteUserRequest, InvalidArgumentException
from dto.logger import logger

app = flask.Blueprint("users", __name__)


def get_collection_from_camera(camera_code):
    return global_variables.db.get_collection_by_camera(camera_code)


@app.route("/register", methods=["POST"])
def register_user():

    try:
        req = RegisterUserRequest(request)

        if not req.id_:
            return InvalidArgumentException(ex="The request is invalid").to_json()
        
        if not req.embedding:
            return InvalidArgumentException(
                ex="embedding is required",
                error_key="embedding"
            ).to_json()
        
        if not req.camera_code:
            return InvalidArgumentException(
                ex="camera_code is required",
                error_key="camera_code"
            ).to_json()
        
        collection_name = get_collection_from_camera(req.camera_code)
        if not collection_name:
            return return_response({
                "message": "REID-00000404",
                "error_key": "camera_not_in_collection",
                "error": f"Camera {req.camera_code} is not registered in any collection"
            })
        
        if not has_collection(global_variables.qdrant_client, collection_name):
            return return_response({
                "message": "REID-00000404",
                "error_key": "collection_not_found",
                "error": f"Collection {collection_name} not found in Qdrant"
            })
        
        embedding = base64_to_embedding(req.embedding)
        if not embedding:
            return InvalidArgumentException(
                ex="Invalid embedding format",
                error_key="embedding"
            ).to_json()
        
        if not validate_embedding(embedding, global_variables.dimension):
            return InvalidArgumentException(
                ex=f"Embedding dimension mismatch. Expected {global_variables.dimension}, got {len(embedding)}",
                error_key="embedding_dimension"
            ).to_json()
        
        user_id = global_variables.get_next_user_id(collection_name)
        
        success_pg = global_variables.db.add_user(
            id_=req.id_,
            user_id=user_id,
            collection_name=collection_name,
            camera_code=req.camera_code,
            extra_info=req.extra_info
        )
        if not success_pg:
            return return_response({
                "message": "REID-00000500",
                "error_key": "pg_insert_failed",
                "error": "Failed to insert user into PostgreSQL"
            })
        
        payload = {
            "id": req.id_,
            "user_id": user_id,
            "camera_code": req.camera_code,
            "collection_name": collection_name,
            "extra_info": req.extra_info
        }
        
        success = insert_vector(
            client=global_variables.qdrant_client,
            collection_name=collection_name,
            point_id=user_id,
            vector=embedding,
            payload=payload
        )
        
        if not success:
            return return_response({
                "message": "REID-00000500",
                "error_key": "insert_failed",
                "error": "Failed to insert vector into Qdrant"
            })
        
        logger.info(f"Registered user {user_id} in collection {collection_name} from camera {req.camera_code}")
        
        return return_response({
            "message": "REID-00000000",
            "object": {
                "id": req.id_,
                "user_id": user_id,
                "collection_name": collection_name,
                "camera_code": req.camera_code,
                "msg": "registered"
            }
        })
        
    except Exception as ex:
        logger.error(f"Error registering user: {str(ex)}")
        return return_response({
            "error": str(ex),
            "message": "REID-00000500",
            "error_key": "exception"
        })


@app.route("/delete", methods=["POST"])
def delete_user():

    try:
        req = DeleteUserRequest(request)
        
        collection_name = req.collection_name
        if not collection_name and req.camera_code:
            collection_name = get_collection_from_camera(req.camera_code)
            
        if not collection_name:
            return InvalidArgumentException(
                ex="collection_name or camera_code is required",
                error_key="collection_name"
            ).to_json()
        
        if not req.user_ids or not isinstance(req.user_ids, list):
            return InvalidArgumentException(
                ex="user_ids is required and must be a list",
                error_key="user_ids"
            ).to_json()
        
        if not has_collection(global_variables.qdrant_client, collection_name):
            return return_response({
                "message": "REID-00000404",
                "error_key": "collection_not_found",
                "error": f"Collection {collection_name} not found"
            })
        
        success_qdrant = delete_vectors(
            client=global_variables.qdrant_client,
            collection_name=collection_name,
            point_ids=req.user_ids
        )
        
        if not success_qdrant:
            return return_response({
                "message": "REID-00000500",
                "error_key": "delete_failed_qdrant",
                "error": "Failed to delete vectors from Qdrant"
            })

        success_pg = global_variables.db.delete_users(
            collection_name=collection_name,
            user_ids=req.user_ids
        )
        
        if not success_pg:
            logger.warning(f"Failed to delete users {req.user_ids} from PostgreSQL, but Qdrant deletion succeeded")
            # We continue because Qdrant is the primary source for search, 
            # but we log the inconsistency.
        
        logger.info(f"Deleted users {req.user_ids} from collection {collection_name}")
        
        return return_response({
            "message": "REID-00000000",
            "object": {
                "collection_name": collection_name,
                "deleted_user_ids": req.user_ids,
                "msg": "deleted"
            }
        })
        
    except Exception as ex:
        logger.error(f"Error deleting users: {str(ex)}")
        return return_response({
            "error": str(ex),
            "message": "REID-00000500",
            "error_key": "exception"
        })


@app.route("/info", methods=["POST"])
def get_user_info():
    try:
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        collection_name = r_dict.get("collection_name")
        user_ids = r_dict.get("user_ids", [])
        
        if not collection_name:
            return InvalidArgumentException(
                ex="collection_name is required",
                error_key="collection_name"
            ).to_json()
        
        if not user_ids or not isinstance(user_ids, list):
            return InvalidArgumentException(
                ex="user_ids is required and must be a list",
                error_key="user_ids"
            ).to_json()
        
        if not has_collection(global_variables.qdrant_client, collection_name):
            return return_response({
                "message": "REID-00000404",
                "error_key": "collection_not_found",
                "error": f"Collection {collection_name} not found"
            })
        
        users = retrieve_vectors(
            client=global_variables.qdrant_client,
            collection_name=collection_name,
            point_ids=user_ids
        )
        
        user_info = []
        for user in users:
            user_info.append({
                "user_id": user.get("id"),
                "payload": user.get("payload", {})
            })
        
        return return_response({
            "message": "REID-00000000",
            "object": {
                "collection_name": collection_name,
                "users": user_info,
                "total": len(user_info),
                "msg": "success"
            }
        })
        
    except Exception as ex:
        logger.error(f"Error getting user info: {str(ex)}")
        return return_response({
            "error": str(ex),
            "message": "REID-00000500",
            "error_key": "exception"
        })


@app.route("/list", methods=["POST"])
def list_users():
    try:
        content = request.data
        if not content:
            return InvalidArgumentException(ex="Empty request body").to_json()
            
        r_dict = json.loads(content.decode("utf-8"))
        collection_name = r_dict.get("collection_name")
        limit = r_dict.get("limit", None)
        offset = r_dict.get("offset", 0)
        
        if not collection_name:
            return InvalidArgumentException(
                ex="collection_name is required",
                error_key="collection_name"
            ).to_json()
            
        if not has_collection(global_variables.qdrant_client, collection_name):
            return return_response({
                "message": "REID-00000404",
                "error_key": "collection_not_found",
                "error": f"Collection {collection_name} not found"
            })
            
        users = global_variables.db.get_users_by_collection(collection_name, limit, offset)
        total = global_variables.db.count_users_by_collection(collection_name)
        
        return return_response({
            "message": "REID-00000000",
            "object": {
                "collection_name": collection_name,
                "users": users,
                "total_in_page": len(users),
                "total": total,
                "limit": limit,
                "offset": offset,
                "msg": "success"
            }
        })
        
    except Exception as ex:
        logger.error(f"Error listing users: {str(ex)}")
        return return_response({
            "error": str(ex),
            "message": "REID-00000500",
            "error_key": "exception"
        })
