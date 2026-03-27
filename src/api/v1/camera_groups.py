import json
import flask
from flask import request

from common_utils import return_response
from global_variables import global_variables
from obj.qdrant import (
    create_collection, delete_collection, has_collection,
    get_collections, info_collection
)
from dto.request import (
    CreateCameraGroupRequest, AddCameraToGroupRequest,
    RemoveCameraFromGroupRequest, DeleteCameraGroupRequest,
    InvalidArgumentException
)
from dto.logger import logger

app = flask.Blueprint("camera_groups", __name__)


@app.route("/create", methods=["POST"])
def create_camera_group():

    try:
        req = CreateCameraGroupRequest(request)
        
        if not req.collection_name:
            return InvalidArgumentException(
                ex="collection_name is required",
                error_key="collection_name"
            ).to_json()
        
        if not isinstance(req.cameras, list):
            return InvalidArgumentException(
                ex="cameras must be a list",
                error_key="cameras"
            ).to_json()
        
        if global_variables.db.collection_exists(req.collection_name):
            return InvalidArgumentException(
                ex=f"Collection {req.collection_name} already exists",
                error_key="collection_exists"
            ).to_json()
        
        for camera in req.cameras:
            if global_variables.db.camera_exists(camera):
                existing_collection = global_variables.db.get_collection_by_camera(camera)
                return InvalidArgumentException(
                    ex=f"Camera {camera} already belongs to collection {existing_collection}",
                    error_key="camera_exists"
                ).to_json()
        
        result = create_collection(
            client=global_variables.qdrant_client,
            name=req.collection_name,
            distance_type=global_variables.distance_metric,
            dim=global_variables.dimension,
            hnsw_config=global_variables.default_param_hnsw_construct,
            shards_num=6
        )
        
        if result is None:
            return return_response({
                "message": "REID-00000500",
                "error_key": "create_collection",
                "error": "Failed to create collection in Qdrant"
            })
        
        db_result = global_variables.db.create_collection(
            collection_name=req.collection_name,
            description=req.description,
            cameras=req.cameras
        )
        
        if db_result is None:
            delete_collection(global_variables.qdrant_client, req.collection_name)
            return return_response({
                "message": "REID-00000500",
                "error_key": "create_collection_db",
                "error": "Failed to create collection in database"
            })
        
        logger.info(f"Created collection {req.collection_name} with cameras: {req.cameras}")
        
        return return_response({
            "message": "REID-00000000",
            "object": {
                "collection_name": req.collection_name,
                "cameras": req.cameras,
                "msg": "created"
            }
        })
        
    except Exception as ex:
        logger.error(f"Error creating collection: {str(ex)}")
        return return_response({
            "error": str(ex),
            "message": "REID-00000500",
            "error_key": "exception"
        })


@app.route("/add_camera", methods=["POST"])
def add_camera_to_group():

    try:
        req = AddCameraToGroupRequest(request)
        
        if not req.collection_name:
            return InvalidArgumentException(
                ex="collection_name is required",
                error_key="collection_name"
            ).to_json()
        
        if not req.cameras or not isinstance(req.cameras, list):
            return InvalidArgumentException(
                ex="cameras must be a list",
                error_key="cameras"
            ).to_json()
        
        for camera_code in req.cameras:
            if global_variables.db.camera_exists(camera_code):
                existing_collection = global_variables.db.get_collection_by_camera(camera_code)
                return InvalidArgumentException(
                    ex=f"Camera {camera_code} already belongs to collection {existing_collection}",
                    error_key="camera_exists"
                ).to_json()
        
        # Check collection exists
        if not global_variables.db.collection_exists(req.collection_name):
            return return_response({
                "message": "REID-00000404",
                "error_key": "collection_not_found",
                "error": f"Collection {req.collection_name} not found"
            })
        
        # Add camera to collection
        for camera_code in req.cameras:
            success = global_variables.db.add_camera_to_collection(camera_code, req.collection_name)
            if not success:
                return return_response({
                    "message": "REID-00000500",
                    "error_key": "add_camera_failed",
                    "error": f"Failed to add camera {camera_code} to collection"
                })
        
        # Get updated cameras list
        cameras = global_variables.db.get_cameras_in_collection(req.collection_name)
        
        logger.info(f"Added cameras {req.cameras} to collection {req.collection_name}")
        
        return return_response({
            "message": "REID-00000000",
            "object": {
                "collection_name": req.collection_name,
                "added_cameras": req.cameras,
                "cameras": cameras,
                "msg": "cameras added"
            }
        })
        
    except Exception as ex:
        logger.error(f"Error adding camera to collection: {str(ex)}")
        return return_response({
            "error": str(ex),
            "message": "REID-00000500",
            "error_key": "exception"
        })


@app.route("/remove_camera", methods=["POST"])
def remove_camera_from_group():

    try:
        req = RemoveCameraFromGroupRequest(request)
        
        if not req.collection_name:
            return InvalidArgumentException(
                ex="collection_name is required",
                error_key="collection_name"
            ).to_json()

        if not req.cameras or not isinstance(req.cameras, list):
            return InvalidArgumentException(
                ex="cameras must be a list",
                error_key="cameras"
            ).to_json()
        
        # Check collection exists
        collection_info = global_variables.db.get_collection(req.collection_name)
        if not collection_info:
            return return_response({
                "message": "REID-00000404",
                "error_key": "collection_not_found",
                "error": f"Collection {req.collection_name} not found"
            })

        
        # Check if camera is in this collection
        collection_cameras = collection_info.get("cameras", [])
        cameras_to_remove = []
        for camera_code in req.cameras:
            if camera_code not in collection_cameras:
                return InvalidArgumentException(
                    ex=f"Camera {camera_code} not in collection {req.collection_name}",
                    error_key="camera_not_in_collection"
                ).to_json()
            cameras_to_remove.append(camera_code)
        
        # Remove camera from collection
        for camera_code in cameras_to_remove:
            success = global_variables.db.remove_camera_from_collection(camera_code, req.collection_name)
            if not success:
                return return_response({
                    "message": "REID-00000500",
                    "error_key": "remove_camera_failed",
                    "error": f"Failed to remove camera {camera_code} from collection"
                })
        
        # Get updated cameras list
        cameras = global_variables.db.get_cameras_in_collection(req.collection_name)
        
        logger.info(f"Removed cameras {cameras_to_remove} from collection {req.collection_name}")
        
        return return_response({
            "message": "REID-00000000",
            "object": {
                "collection_name": req.collection_name,
                "removed_cameras": cameras_to_remove,
                "cameras": cameras,
                "msg": "cameras removed"
            }
        })
        
    except Exception as ex:
        logger.error(f"Error removing camera from collection: {str(ex)}")
        return return_response({
            "error": str(ex),
            "message": "REID-00000500",
            "error_key": "exception"
        })


@app.route("/delete", methods=["POST"])
def delete_camera_group():

    try:
        req = DeleteCameraGroupRequest(request)
        
        if not req.collection_name:
            return InvalidArgumentException(
                ex="collection_name is required",
                error_key="collection_name"
            ).to_json()
        
        # Check collection exists in database
        if not global_variables.db.collection_exists(req.collection_name):
            return return_response({
                "message": "REID-00000404",
                "error_key": "collection_not_found",
                "error": f"Collection {req.collection_name} not found"
            })
        
        # Delete Qdrant collection
        if has_collection(global_variables.qdrant_client, req.collection_name):
            delete_collection(global_variables.qdrant_client, req.collection_name)
        
        # Delete from database (cascades to cameras and counter)
        success = global_variables.db.delete_collection(req.collection_name)
        if not success:
            return return_response({
                "message": "REID-00000500",
                "error_key": "delete_collection_failed",
                "error": "Failed to delete collection"
            })
        
        logger.info(f"Deleted collection {req.collection_name}")
        
        return return_response({
            "message": "REID-00000000",
            "object": {
                "collection_name": req.collection_name,
                "msg": "deleted"
            }
        })
        
    except Exception as ex:
        logger.error(f"Error deleting collection: {str(ex)}")
        return return_response({
            "error": str(ex),
            "message": "REID-00000500",
            "error_key": "exception"
        })


@app.route("/list", methods=["GET", "POST"])
def list_camera_groups():

    try:
        collections = global_variables.db.get_all_collections()
        
        result_collections = []
        for collection_info in collections:
            collection_name = collection_info.get("collection_name")
            # Get collection stats from Qdrant
            if has_collection(global_variables.qdrant_client, collection_name):
                col_info = info_collection(
                    global_variables.qdrant_client, collection_name
                )
                collection_info["user_count"] = col_info.get("count", 0)
            result_collections.append(collection_info)
        
        return return_response({
            "message": "REID-00000000",
            "object": {
                "collections": result_collections,
                "total": len(result_collections),
                "msg": "success"
            }
        })
        
    except Exception as ex:
        logger.error(f"Error listing collections: {str(ex)}")
        return return_response({
            "error": str(ex),
            "message": "REID-00000500",
            "error_key": "exception"
        })


@app.route("/info", methods=["POST"])
def get_camera_group_info():

    try:
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        collection_name = r_dict.get("collection_name")
        
        if not collection_name:
            return InvalidArgumentException(
                ex="collection_name is required",
                error_key="collection_name"
            ).to_json()
        
        collection_info = global_variables.db.get_collection(collection_name)
        
        if not collection_info:
            return return_response({
                "message": "REID-00000404",
                "error_key": "collection_not_found",
                "error": f"Collection {collection_name} not found"
            })
        
        # Get collection stats from Qdrant
        if has_collection(global_variables.qdrant_client, collection_name):
            col_info = info_collection(
                global_variables.qdrant_client, collection_name
            )
            collection_info["user_count"] = col_info.get("count", 0)
            collection_info["status"] = col_info.get("status", 0)
        
        return return_response({
            "message": "REID-00000000",
            "object": {
                "result": collection_info,
                "msg": "success"
            }
        })
        
    except Exception as ex:
        logger.error(f"Error getting collection info: {str(ex)}")
        return return_response({
            "error": str(ex),
            "message": "REID-00000500",
            "error_key": "exception"
        })
