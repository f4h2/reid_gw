import json
import uuid
import flask
from flask import request

from common_utils import return_response, base64_to_embedding, validate_embedding
from global_variables import global_variables
from obj.qdrant import (
    insert_vector, insert_batch, delete_vectors, retrieve_vectors, has_collection,
    delete_by_payload, retrieve_by_payload, delete_by_batch_payload, update_payload_by_filter
)
from dto.request import (
    RegisterUserRequest, RegisterMultiUserRequest, DeleteUserRequest, InvalidArgumentException,
    AddEmbeddingRequest, LockUserRequest, UnlockUserRequest, UpdateEmbeddingRequest,
    UpdateUserExtraInfoRequest
)
from obj.cache import cache
from dto.logger import logger

app = flask.Blueprint("users", __name__)


def get_group_from_camera(camera_code):
    return global_variables.db.get_group_by_camera(camera_code)


@app.route("/register", methods=["POST"])
def register_user():

    try:
        req = RegisterUserRequest(request)

        if not req.id_:
            return InvalidArgumentException(ex="The request is invalid").to_json()
        
        if not req.face_embedding and not req.body_embeddings:
            return InvalidArgumentException(
                ex="Either face_embedding or body_embeddings are required",
                error_key="embedding"
            ).to_json()
        
        if len(req.body_embeddings) > 4:
            return InvalidArgumentException(
                ex="Maximum of 4 body embeddings allowed during registration",
                error_key="too_many_body_embeddings"
            ).to_json()
            
        if not req.camera_code:
            return InvalidArgumentException(
                ex="camera_code is required",
                error_key="camera_code"
            ).to_json()
        
        group_name = get_group_from_camera(req.camera_code)
        if not group_name:
            return return_response({
                "message": "REID-00000404",
                "error_key": "camera_not_in_group",
                "error": f"Camera {req.camera_code} is not registered in any group"
            })
        
        group_info = global_variables.db.get_group(group_name)
        if not group_info:
            return return_response({
                "message": "REID-00000404",
                "error_key": "group_not_found",
                "error": f"Group {group_name} not found in database"
            })
        
        face_col = group_info.get("collection_face") or f"{group_name}_face"
        body_col = group_info.get("collection_body") or f"{group_name}_body"

        # Validate and prepare face embedding if present
        face_emb = None
        if req.face_embedding:
            face_emb = base64_to_embedding(req.face_embedding)
            if not face_emb:
                return InvalidArgumentException(
                    ex="Invalid face_embedding format",
                    error_key="face_embedding"
                ).to_json()
            if not validate_embedding(face_emb, global_variables.face_dimension):
                return InvalidArgumentException(
                    ex=f"Face embedding dimension mismatch. Expected {global_variables.face_dimension}, got {len(face_emb)}",
                    error_key="face_embedding_dimension"
                ).to_json()
            if not has_collection(global_variables.qdrant_client, face_col):
                return return_response({
                    "message": "REID-00000404",
                    "error_key": "group_not_found",
                    "error": f"Qdrant face collection {face_col} not found"
                })

        # Validate and prepare body embeddings if present
        body_embs = []
        if req.body_embeddings:
            if not has_collection(global_variables.qdrant_client, body_col):
                return return_response({
                    "message": "REID-00000404",
                    "error_key": "group_not_found",
                    "error": f"Qdrant body collection {body_col} not found"
                })
            
            for i, b64 in enumerate(req.body_embeddings):
                emb = base64_to_embedding(b64)
                if not emb:
                    return InvalidArgumentException(
                        ex=f"Invalid body_embedding format at index {i}",
                        error_key=f"body_embedding_{i}"
                    ).to_json()
                if not validate_embedding(emb, global_variables.body_dimension):
                    return InvalidArgumentException(
                        ex=f"Body embedding dimension mismatch at index {i}. Expected {global_variables.body_dimension}, got {len(emb)}",
                        error_key=f"body_embedding_dimension_{i}"
                    ).to_json()
                body_embs.append(emb)

        user_id = global_variables.get_next_user_id(group_name)
        
        success_pg = global_variables.db.add_user(
            id_=req.id_,
            user_id=user_id,
            group_name=group_name,
            camera_code=req.camera_code,
            extra_info=req.extra_info
        )
        if not success_pg:
            return return_response({
                "message": "REID-00000500",
                "error_key": "pg_insert_failed",
                "error": "Failed to insert user into PostgreSQL"
            })
        
        # Insert Face Vector
        if face_emb:
            face_payload = {
                "id": req.id_,
                "user_id": user_id,
                "camera_code": req.camera_code,
                "group_name": group_name,
                "extra_info": req.extra_info,
                "embedding_type": "face",
                "embedding_index": 1
            }
            insert_vector(
                client=global_variables.qdrant_client,
                collection_name=face_col,
                point_id=str(uuid.uuid4()),
                vector=face_emb,
                payload=face_payload
            )

        # Insert Body Vectors
        for i, emb in enumerate(body_embs):
            body_payload = {
                "id": req.id_,
                "user_id": user_id,
                "camera_code": req.camera_code,
                "group_name": group_name,
                "extra_info": req.extra_info,
                "embedding_type": "body",
                "embedding_index": i + 1 
            }
            insert_vector(
                client=global_variables.qdrant_client,
                collection_name=body_col,
                point_id=str(uuid.uuid4()),
                vector=emb,
                payload=body_payload
            )
        
        logger.info(f"Registered user {user_id} in group {group_name} with {len(body_embs)} bodies from camera {req.camera_code}")
        
        return return_response({
            "message": "REID-00000000",
            "object": {
                "id": req.id_,
                "user_id": user_id,
                "group_name": group_name,
                "camera_code": req.camera_code,
                "msg": "registered",
                "face_registered": face_emb is not None,
                "body_embeddings_count": len(body_embs)
            }
        })
        
    except Exception as ex:
        logger.error(f"Error registering user: {str(ex)}")
        return return_response({
            "error": str(ex),
            "message": "REID-00000500",
            "error_key": "exception"
        })



@app.route("/add_body_embedding", methods=["POST"])
def add_body_embedding_user():
    try:
        req = AddEmbeddingRequest(request)

        if not req.user_id:
            return InvalidArgumentException(ex="user_id is required", error_key="user_id").to_json()
        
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
        
        group_name = get_group_from_camera(req.camera_code)
        if not group_name:
            return return_response({
                "message": "REID-00000404",
                "error_key": "camera_not_in_group",
                "error": f"Camera {req.camera_code} is not registered in any group"
            })
        
        group_info = global_variables.db.get_group(group_name)
        if not group_info:
            return return_response({
                "message": "REID-00000404",
                "error_key": "group_not_found",
                "error": f"Group {group_name} not found in database"
            })
        
        face_col = group_info.get("collection_face") or f"{group_name}_face"
        body_col = group_info.get("collection_body") or f"{group_name}_body"

        if not has_collection(global_variables.qdrant_client, face_col) or \
            not has_collection(global_variables.qdrant_client, body_col):
            return return_response({
                "message": "REID-00000404",
                "error_key": "group_not_found",
                "error": f"One or both collections ({face_col}, {body_col}) not found in Qdrant"
            })

        # Check existing body embeddings count
        user_id_val = int(req.user_id) if isinstance(req.user_id, (str, int)) and str(req.user_id).isdigit() else req.user_id
        
        existing_points_face = retrieve_by_payload(
            client=global_variables.qdrant_client,
            collection_name=face_col,
            key="user_id",
            value=user_id_val
        )
        
        existing_points_body = retrieve_by_payload(
            client=global_variables.qdrant_client,
            collection_name=body_col,
            key="user_id",
            value=user_id_val
        )
        
        existing_points = existing_points_face or existing_points_body
        if not existing_points:
            return return_response({
                "message": "REID-00000404",
                "error_key": "user_not_found",
                "error": f"User with user_id {req.user_id} not found in {group_name}"
            })

        if len(existing_points_body) >= 4:
            return InvalidArgumentException(
                ex="Maximum of 4 body embeddings allowed per user",
                error_key="too_many_body_embeddings"
            ).to_json()

        # Find next available body index (1-4)
        existing_body_indices = [p.get("payload", {}).get("embedding_index", 0) for p in existing_points_body]
        available_indices = [idx for idx in [1, 2, 3, 4] if idx not in existing_body_indices]
        if not available_indices:
             return InvalidArgumentException(
                ex="No available body embedding index found (1-4)",
                error_key="no_available_index"
            ).to_json()
            
        next_index = min(available_indices)
            
        first_point = existing_points[0]
        payload_ref = first_point.get("payload", {})
        id_ = payload_ref.get("id") 
        user_id = payload_ref.get("user_id") 
        extra_info = payload_ref.get("extra_info", {})
        
        # Process new embedding
        embedding = base64_to_embedding(req.embedding)
        if not embedding:
            return InvalidArgumentException(
                ex="Invalid embedding format",
                error_key="embedding"
            ).to_json()
        
        if not validate_embedding(embedding, global_variables.body_dimension):
            return InvalidArgumentException(
                ex=f"Embedding dimension mismatch. Expected {global_variables.body_dimension}, got {len(embedding)}",
                error_key="embedding_dimension"
            ).to_json()

        # Prepare new point
        new_point_id = str(uuid.uuid4())
        new_payload = {
            "id": id_,
            "user_id": user_id,
            "camera_code": req.camera_code,
            "group_name": group_name,
            "extra_info": extra_info,
            "embedding_index": next_index,
            "embedding_type": "body"
        }

        success = insert_vector(
            client=global_variables.qdrant_client,
            collection_name=body_col,
            point_id=new_point_id,
            vector=embedding,
            payload=new_payload
        )

        if not success:
            return return_response({
                "message": "REID-00000500",
                "error_key": "insert_failed",
                "error": "Failed to insert additional vector into Qdrant"
            })

        logger.info(f"Added embedding index {next_index} for user {user_id} in group {group_name}")

        return return_response({
            "message": "REID-00000000",
            "object": {
                "id": id_,
                "user_id": user_id,
                "group_name": group_name,
                "embedding_index": next_index,
                "total_body_embeddings": len(existing_points_body) + 1,
                "msg": "embedding added"
            }
        })

    except Exception as ex:
        logger.error(f"Error adding embedding: {str(ex)}")
        return return_response({
            "error": str(ex),
            "message": "REID-00000500",
            "error_key": "exception"
        })


@app.route("/update_face_embedding", methods=["POST"])
def update_face_embedding_user():
    try:
        req = UpdateEmbeddingRequest(request)
        if not req.user_id:
            return InvalidArgumentException(ex="user_id is required", error_key="user_id").to_json()
        if not req.face_embedding:
            return InvalidArgumentException(ex="face_embedding is required", error_key="face_embedding").to_json()
        if not req.camera_code:
            return InvalidArgumentException(ex="camera_code is required", error_key="camera_code").to_json()

        group_name = get_group_from_camera(req.camera_code)
        if not group_name:
            return return_response({"message": "REID-00000404", "error_key": "camera_not_in_group"})
        
        group_info = global_variables.db.get_group(group_name)
        face_col = group_info.get("collection_face") or f"{group_name}_face"
        body_col = group_info.get("collection_body") or f"{group_name}_body"

        user_id_val = int(req.user_id) if isinstance(req.user_id, (str, int)) and str(req.user_id).isdigit() else req.user_id
        
        existing_points_face = retrieve_by_payload(
            client=global_variables.qdrant_client,
            collection_name=face_col,
            key="user_id",
            value=user_id_val
        )
        
        point_id = None
        payload = None

        if existing_points_face:
            # Update existing face point
            point_id = existing_points_face[0].get("id")
            payload = existing_points_face[0].get("payload", {})
        else:
            # Check body collection for metadata first (often has latest camera_code)
            existing_points_body = retrieve_by_payload(
                client=global_variables.qdrant_client,
                collection_name=body_col,
                key="user_id",
                value=user_id_val
            )
            
            if existing_points_body:
                # Create new face point using body metadata
                point_id = str(uuid.uuid4())
                ref_payload = existing_points_body[0].get("payload", {})
                payload = {
                    "id": ref_payload.get("id"),
                    "user_id": ref_payload.get("user_id"),
                    "camera_code": req.camera_code,
                    "group_name": group_name,
                    "extra_info": ref_payload.get("extra_info", {}),
                    "embedding_type": "face",
                    "embedding_index": 1
                }
            else:
                return return_response({"message": "REID-00000404", "error_key": "user_not_found", "error": f"User with user_id {req.user_id} not found in {group_name}"})
        
        embedding = base64_to_embedding(req.face_embedding)
        if not embedding or not validate_embedding(embedding, global_variables.face_dimension):
             return InvalidArgumentException(ex="Invalid embedding", error_key="face_embedding").to_json()

        success = insert_vector(
            client=global_variables.qdrant_client,
            collection_name=face_col,
            point_id=point_id,
            vector=embedding,
            payload=payload 
        )

        if not success:
            return return_response({"message": "REID-00000500", "error_key": "update_failed"})

        msg = "face embedding updated" if existing_points_face else "face embedding added"
        return return_response({"message": "REID-00000000", "object": {"msg": msg}})

    except Exception as ex:
        logger.error(f"Error updating face embedding: {str(ex)}")
        return return_response({"error": str(ex), "message": "REID-00000500", "error_key": "exception"})


@app.route("/update_body_embedding", methods=["POST"])
def update_body_embedding_user():
    try:
        req = UpdateEmbeddingRequest(request)
        if not req.user_id:
            return InvalidArgumentException(ex="user_id is required", error_key="user_id").to_json()
        if not req.body_embedding:
            return InvalidArgumentException(ex="body_embedding is required", error_key="body_embedding").to_json()
        if req.body_index is None:
            return InvalidArgumentException(ex="body_index is required", error_key="body_index").to_json()
        if not req.camera_code:
            return InvalidArgumentException(ex="camera_code is required", error_key="camera_code").to_json()

        group_name = get_group_from_camera(req.camera_code)
        if not group_name:
            return return_response({"message": "REID-00000404", "error_key": "camera_not_in_group"})
        
        group_info = global_variables.db.get_group(group_name)
        body_col = group_info.get("collection_body") or f"{group_name}_body"

        user_id_val = int(req.user_id) if isinstance(req.user_id, (str, int)) and str(req.user_id).isdigit() else req.user_id
        
        # Specifically retrieve the body point with this index
        existing_points = retrieve_by_payload(
            client=global_variables.qdrant_client,
            collection_name=body_col,
            key="user_id",
            value=user_id_val
        )
        
        target_point = None
        for p in existing_points:
            if p.get("payload", {}).get("embedding_index") == int(req.body_index):
                target_point = p
                break
        
        if target_point is None:
            return return_response({"message": "REID-00000404", "error_key": "embedding_index_not_found"})

        point_id = target_point.get("id")
        payload = target_point.get("payload", {})
        
        embedding = base64_to_embedding(req.body_embedding)
        if not embedding or not validate_embedding(embedding, global_variables.body_dimension):
             return InvalidArgumentException(ex="Invalid embedding", error_key="body_embedding").to_json()

        success = insert_vector(
            client=global_variables.qdrant_client,
            collection_name=body_col,
            point_id=point_id,
            vector=embedding,
            payload=payload
        )

        if not success:
            return return_response({"message": "REID-00000500", "error_key": "update_failed"})

        return return_response({"message": "REID-00000000", "object": {"msg": f"body embedding at index {req.body_index} updated"}})

    except Exception as ex:
        logger.error(f"Error updating body embedding: {str(ex)}")
        return return_response({"error": str(ex), "message": "REID-00000500"})


@app.route("/update_extra_info", methods=["POST"])
def update_user_extra_info():
    try:
        req = UpdateUserExtraInfoRequest(request)
        if not req.user_id:
             return InvalidArgumentException(ex="user_id is required", error_key="user_id").to_json()
        
        group_name = req.group_name
        if not group_name and req.camera_code:
            group_name = get_group_from_camera(req.camera_code)
            
        if not group_name:
             return InvalidArgumentException(ex="group_name or camera_code is required", error_key="group_name").to_json()

        group_info = global_variables.db.get_group(group_name)
        if not group_info:
            return return_response({"message": "REID-00000404", "error_key": "group_not_found"})

        face_col = group_info.get("collection_face") or f"{group_name}_face"
        body_col = group_info.get("collection_body") or f"{group_name}_body"

        user_id_val = int(req.user_id) if isinstance(req.user_id, (str, int)) and str(req.user_id).isdigit() else req.user_id

        # Retrieve points from Qdrant to update payloads
        # Update Face Collection
        points_face = retrieve_by_payload(
            client=global_variables.qdrant_client,
            collection_name=face_col,
            key="user_id",
            value=user_id_val
        )
        
        success_face = True
        if points_face:
            ids, payloads, vectors = [], [], []
            for p in points_face:
                payload = p.get("payload", {})
                payload["extra_info"] = req.extra_info
                ids.append(p.get("id"))
                payloads.append(payload)
                vectors.append(p.get("vector"))
            
            success_face = insert_batch(
                client=global_variables.qdrant_client,
                collection_name=face_col,
                ids=ids,
                payloads=payloads,
                vectors=vectors
            )

        # Update Body Collection
        points_body = retrieve_by_payload(
            client=global_variables.qdrant_client,
            collection_name=body_col,
            key="user_id",
            value=user_id_val
        )
        
        success_body = True
        if points_body:
            ids, payloads, vectors = [], [], []
            for p in points_body:
                payload = p.get("payload", {})
                payload["extra_info"] = req.extra_info
                ids.append(p.get("id"))
                payloads.append(payload)
                vectors.append(p.get("vector"))
            
            success_body = insert_batch(
                client=global_variables.qdrant_client,
                collection_name=body_col,
                ids=ids,
                payloads=payloads,
                vectors=vectors
            )

        # Update PostgreSQL
        success_pg = global_variables.db.update_user_info(
            group_name=group_name, 
            user_id=user_id_val, 
            extra_info=req.extra_info, 
            camera_code=None
        )

        return return_response({
            "message": "REID-00000000",
            "object": {
                "msg": "user info updated",
                "qdrant_face": success_face,
                "qdrant_body": success_body,
                "postgres": success_pg
            }
        })

    except Exception as ex:
        logger.error(f"Error updating extra info: {str(ex)}")
        return return_response({"error": str(ex), "message": "REID-00000500", "error_key": "exception"})


@app.route("/delete", methods=["POST"])
def delete_user():

    try:
        req = DeleteUserRequest(request)
        
        group_name = req.group_name
        if not group_name and req.camera_code:
            group_name = get_group_from_camera(req.camera_code)
            
        if not group_name:
            return InvalidArgumentException(
                ex="group_name or camera_code is required",
                error_key="group_name"
            ).to_json()
        
        if not req.user_ids or not isinstance(req.user_ids, list):
            return InvalidArgumentException(
                ex="user_ids is required and must be a list",
                error_key="user_ids"
            ).to_json()
        
        if not has_collection(global_variables.qdrant_client, f"{group_name}_face"):
            return return_response({
                "message": "REID-00000404",
                "error_key": "group_not_found",
                "error": f"Group {group_name} not found"
            })
        
        # success_qdrant = delete_vectors(
        #     client=global_variables.qdrant_client,
        #     group_name=group_name,
        #     point_ids=req.user_ids
        # )

        group_info = global_variables.db.get_group(group_name)
        if not group_info:
            return return_response({
                "message": "REID-00000404",
                "error_key": "group_not_found",
                "error": f"Group {group_name} not found in database"
            })
            
        face_col = group_info.get("collection_face") or f"{group_name}_face"
        body_col = group_info.get("collection_body") or f"{group_name}_body"

        # delete_by_batch_payload for BOTH collections
        success_qdrant_face = delete_by_batch_payload(
            client=global_variables.qdrant_client,
            collection_name=face_col,
            key="user_id",
            values=[int(i) for i in req.user_ids]
        )
        
        success_qdrant_body = delete_by_batch_payload(
            client=global_variables.qdrant_client,
            collection_name=body_col,
            key="user_id",
            values=[int(i) for i in req.user_ids]
        )

        if not success_qdrant_face and not success_qdrant_body:
            return return_response({
                "message": "REID-00000500",
                "error_key": "delete_failed_qdrant",
                "error": "delete failed in both qdrant collections"
            })

        success_pg = global_variables.db.delete_users(
            group_name=group_name,
            user_ids=req.user_ids
        )
        
        if not success_pg:
            logger.warning(f"Failed to delete users {req.user_ids} from PostgreSQL, but Qdrant deletion succeeded")
            # We continue because Qdrant is the primary source for search, 
            # but we log the inconsistency.
        
        logger.info(f"Deleted users {req.user_ids} from group {group_name}")
        
        return return_response({
            "message": "REID-00000000",
            "object": {
                "group_name": group_name,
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
        group_name = r_dict.get("group_name")
        user_ids = r_dict.get("user_ids")
        
        if not group_name:
            return InvalidArgumentException(
                ex="group_name is required",
                error_key="group_name"
            ).to_json()

        if not has_collection(global_variables.qdrant_client, f"{group_name}_face"):
            return return_response({
                "message": "REID-00000404",
                "error_key": "group_not_found",
                "error": f"Group {group_name} not found"
            })

        group_info = global_variables.db.get_group(group_name)
        if not group_info:
            return return_response({
                "message": "REID-00000404",
                "error_key": "group_not_found",
                "error": f"Group {group_name} not found in database"
            })

        face_col = group_info.get("collection_face") or f"{group_name}_face"
        body_col = group_info.get("collection_body") or f"{group_name}_body"

        users_face = retrieve_by_payload(
            client=global_variables.qdrant_client,
            collection_name=face_col,
            key="user_id",
            value=user_ids
        )

        users_body = retrieve_by_payload(
            client=global_variables.qdrant_client,
            collection_name=body_col,
            key="user_id",
            value=user_ids
        )
        all_results = (users_face or []) + (users_body or [])
        user_info = []
        for user in all_results:
            user_info.append({
                "user_id": user.get("id"),
                "payload": user.get("payload", {})
            })
        
        return return_response({
            "message": "REID-00000000",
            "object": {
                "group_name": group_name,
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
        group_name = r_dict.get("group_name")
        limit = r_dict.get("limit", None)
        offset = r_dict.get("offset", 0)
        
        if not group_name:
            return InvalidArgumentException(
                ex="group_name is required",
                error_key="group_name"
            ).to_json()
            
        if not has_collection(global_variables.qdrant_client, f"{group_name}_face"):
            return return_response({
                "message": "REID-00000404",
                "error_key": "group_not_found",
                "error": f"Group {group_name} not found"
            })
            
        users = global_variables.db.get_users_by_group(group_name, limit, offset)
        total = global_variables.db.count_users_by_group(group_name)
        
        return return_response({
            "message": "REID-00000000",
            "object": {
                "group_name": group_name,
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


@app.route("/lock", methods=["POST"])
def lock_users():
    try:
        req = LockUserRequest(request)
        if not req.user_ids:
            return InvalidArgumentException(ex="user_ids is required", error_key="user_ids").to_json()
        
        group_name = req.group_name
        if not group_name and req.camera_code:
            group_name = global_variables.db.get_group_by_camera(req.camera_code)
            
        cache.lock_users(req.user_ids, group_name=group_name)
        logger.info(f"Locked users: {req.user_ids} for group: {group_name} (camera: {req.camera_code})")
        
        return return_response({
            "message": "REID-00000000",
            "object": {
                "locked_user_ids": req.user_ids,
                "group_name": group_name,
                "msg": "users locked"
            }
        })
    except Exception as ex:
        logger.error(f"Error locking users: {str(ex)}")
        return return_response({
            "error": str(ex),
            "message": "REID-00000500",
            "error_key": "exception"
        })


@app.route("/unlock", methods=["POST"])
def unlock_users():
    try:
        req = UnlockUserRequest(request)
        if not req.user_ids:
            return InvalidArgumentException(ex="user_ids is required", error_key="user_ids").to_json()
        
        group_name = req.group_name
        if not group_name and req.camera_code:
            group_name = global_variables.db.get_group_by_camera(req.camera_code)
            
        cache.unlock_users(req.user_ids, group_name=group_name)
        logger.info(f"Unlocked users: {req.user_ids} for group: {group_name} (camera: {req.camera_code})")
        
        return return_response({
            "message": "REID-00000000",
            "object": {
                "unlocked_user_ids": req.user_ids,
                "group_name": group_name,
                "msg": "users unlocked"
            }
        })
    except Exception as ex:
        logger.error(f"Error unlocking users: {str(ex)}")
        return return_response({
            "error": str(ex),
            "message": "REID-00000500",
            "error_key": "exception"
        })


@app.route("/locked_list", methods=["GET"])
def get_locked_users_api():
    try:
        locked_users = cache.get_locked_users()
        return return_response({
            "message": "REID-00000000",
            "object": {
                "locked_users": locked_users,
                "total": len(locked_users),
                "msg": "success"
            }
        })
    except Exception as ex:
        logger.error(f"Error getting locked users list: {str(ex)}")
        return return_response({
            "error": str(ex),
            "message": "REID-00000500",
            "error_key": "exception"
        })
