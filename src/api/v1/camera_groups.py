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
    ResetCameraGroupRequest, InvalidArgumentException
)
from dto.logger import logger

app = flask.Blueprint("camera_groups", __name__)


@app.route("/create", methods=["POST"])
def create_camera_group():

    try:
        req = CreateCameraGroupRequest(request)
        
        if not req.group_name:
            return InvalidArgumentException(
                ex="group_name is required",
                error_key="group_name"
            ).to_json()
        
        if not isinstance(req.cameras, list):
            return InvalidArgumentException(
                ex="cameras must be a list",
                error_key="cameras"
            ).to_json()
        
        if global_variables.db.group_exists(req.group_name):
            return InvalidArgumentException(
                ex=f"Group {req.group_name} already exists",
                error_key="group_exists"
            ).to_json()
        
        for camera in req.cameras:
            if global_variables.db.camera_exists(camera):
                existing_group = global_variables.db.get_group_by_camera(camera)
                return InvalidArgumentException(
                    ex=f"Camera {camera} already belongs to group {existing_group}",
                    error_key="camera_exists"
                ).to_json()
        
        # Create face collection
        result_face = create_collection(
            client=global_variables.qdrant_client,
            name=f"{req.group_name}_face",
            distance_type=global_variables.distance_metric,
            dim=global_variables.face_dimension,
            hnsw_config=global_variables.default_param_hnsw_construct,
            shards_num=6
        )
        
        # Create body collection
        result_body = create_collection(
            client=global_variables.qdrant_client,
            name=f"{req.group_name}_body",
            distance_type=global_variables.distance_metric,
            dim=global_variables.body_dimension,
            hnsw_config=global_variables.default_param_hnsw_construct,
            shards_num=6
        )
        
        if result_face is None or result_body is None:
            # Cleanup if one fails
            if result_face:
                delete_collection(global_variables.qdrant_client, f"{req.group_name}_face")
            if result_body:
                delete_collection(global_variables.qdrant_client, f"{req.group_name}_body")
                
            return return_response({
                "message": "REID-00000500",
                "error_key": "create_collection",
                "error": "Failed to create one or more collections in Qdrant"
            })
        
        db_result = global_variables.db.create_group(
            group_name=req.group_name,
            collection_face=f"{req.group_name}_face",
            collection_body=f"{req.group_name}_body",
            description=req.description,
            cameras=req.cameras
        )
        
        if db_result is None:
            delete_collection(global_variables.qdrant_client, f"{req.group_name}_face")
            delete_collection(global_variables.qdrant_client, f"{req.group_name}_body")
            return return_response({
                "message": "REID-00000500",
                "error_key": "create_group_db",
                "error": "Failed to create collection in database"
            })
        
        logger.info(f"Created group {req.group_name} with cameras: {req.cameras}")
        
        return return_response({
            "message": "REID-00000000",
            "object": {
                "group_name": req.group_name,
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
        
        if not req.group_name:
            return InvalidArgumentException(
                ex="group_name is required",
                error_key="group_name"
            ).to_json()
        
        if not req.cameras or not isinstance(req.cameras, list):
            return InvalidArgumentException(
                ex="cameras must be a list",
                error_key="cameras"
            ).to_json()
        
        for camera_code in req.cameras:
            if global_variables.db.camera_exists(camera_code):
                existing_group = global_variables.db.get_group_by_camera(camera_code)
                return InvalidArgumentException(
                    ex=f"Camera {camera_code} already belongs to group {existing_group}",
                    error_key="camera_exists"
                ).to_json()
        
        # Check collection exists
        if not global_variables.db.group_exists(req.group_name):
            return return_response({
                "message": "REID-00000404",
                "error_key": "group_not_found",
                "error": f"Group {req.group_name} not found"
            })
        
        # Add camera to group
        for camera_code in req.cameras:
            success = global_variables.db.add_camera_to_group(camera_code, req.group_name)
            if not success:
                return return_response({
                    "message": "REID-00000500",
                    "error_key": "add_camera_failed",
                    "error": f"Failed to add camera {camera_code} to collection"
                })
        
        # Get updated cameras list
        cameras = global_variables.db.get_cameras_in_group(req.group_name)
        
        logger.info(f"Added cameras {req.cameras} to group {req.group_name}")
        
        return return_response({
            "message": "REID-00000000",
            "object": {
                "group_name": req.group_name,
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
        
        if not req.group_name:
            return InvalidArgumentException(
                ex="group_name is required",
                error_key="group_name"
            ).to_json()

        if not req.cameras or not isinstance(req.cameras, list):
            return InvalidArgumentException(
                ex="cameras must be a list",
                error_key="cameras"
            ).to_json()
        
        # Check collection exists
        group_info = global_variables.db.get_group(req.group_name)
        if not group_info:
            return return_response({
                "message": "REID-00000404",
                "error_key": "group_not_found",
                "error": f"Group {req.group_name} not found"
            })

        
        # Check if camera is in this collection
        group_cameras = group_info.get("cameras", [])
        cameras_to_remove = []
        for camera_code in req.cameras:
            if camera_code not in group_cameras:
                return InvalidArgumentException(
                    ex=f"Camera {camera_code} not in group {req.group_name}",
                    error_key="camera_not_in_group"
                ).to_json()
            cameras_to_remove.append(camera_code)
        
        # Remove camera from collection
        for camera_code in cameras_to_remove:
            success = global_variables.db.remove_camera_from_group(camera_code, req.group_name)
            if not success:
                return return_response({
                    "message": "REID-00000500",
                    "error_key": "remove_camera_failed",
                    "error": f"Failed to remove camera {camera_code} from collection"
                })
        
        # Get updated cameras list
        cameras = global_variables.db.get_cameras_in_group(req.group_name)
        
        logger.info(f"Removed cameras {cameras_to_remove} from group {req.group_name}")
        
        return return_response({
            "message": "REID-00000000",
            "object": {
                "group_name": req.group_name,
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
        
        if not req.group_name:
            return InvalidArgumentException(
                ex="group_name is required",
                error_key="group_name"
            ).to_json()
        
        # Check collection exists in database
        if not global_variables.db.group_exists(req.group_name):
            return return_response({
                "message": "REID-00000404",
                "error_key": "group_not_found",
                "error": f"Group {req.group_name} not found"
            })
        
        # Delete Qdrant collections
        if has_collection(global_variables.qdrant_client, f"{req.group_name}_face"):
            delete_collection(global_variables.qdrant_client, f"{req.group_name}_face")
        if has_collection(global_variables.qdrant_client, f"{req.group_name}_body"):
            delete_collection(global_variables.qdrant_client, f"{req.group_name}_body")
        
        # Delete from database (cascades to cameras and counter)
        success = global_variables.db.delete_group(req.group_name)
        if not success:
            return return_response({
                "message": "REID-00000500",
                "error_key": "delete_group_failed",
                "error": "Failed to delete collection"
            })
        
        logger.info(f"Deleted group {req.group_name}")
        
        return return_response({
            "message": "REID-00000000",
            "object": {
                "group_name": req.group_name,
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


@app.route("/reset", methods=["POST"])
def reset_camera_group():

    try:
        req = ResetCameraGroupRequest(request)
        
        if not req.group_name:
            return InvalidArgumentException(
                ex="group_name is required",
                error_key="group_name"
            ).to_json()
        
        group_info = global_variables.db.get_group(req.group_name)
        if not group_info:
            return return_response({
                "message": "REID-00000404",
                "error_key": "group_not_found",
                "error": f"Group {req.group_name} not found"
            })
        
        face_col = group_info.get("collection_face") or f"{req.group_name}_face"
        body_col = group_info.get("collection_body") or f"{req.group_name}_body"

        # Recreate Qdrant collections (this deletes them if they exist)
        result_face = create_collection(
            client=global_variables.qdrant_client,
            name=face_col,
            distance_type=global_variables.distance_metric,
            dim=global_variables.face_dimension,
            hnsw_config=global_variables.default_param_hnsw_construct,
            shards_num=6
        )
        
        result_body = create_collection(
            client=global_variables.qdrant_client,
            name=body_col,
            distance_type=global_variables.distance_metric,
            dim=global_variables.body_dimension,
            hnsw_config=global_variables.default_param_hnsw_construct,
            shards_num=6
        )
        
        if result_face is None or result_body is None:
            return return_response({
                "message": "REID-00000500",
                "error_key": "reset_collection",
                "error": "Failed to reset one or more collections in Qdrant"
            })
        
        # Reset database records (delete users and reset counter)
        success = global_variables.db.reset_group(req.group_name)
        if not success:
            return return_response({
                "message": "REID-00000500",
                "error_key": "reset_group_db_failed",
                "error": "Failed to reset group data in database"
            })
        
        logger.info(f"Reset group {req.group_name}")
        
        return return_response({
            "message": "REID-00000000",
            "object": {
                "group_name": req.group_name,
                "msg": "reset"
            }
        })
        
    except Exception as ex:
        logger.error(f"Error resetting collection: {str(ex)}")
        return return_response({
            "error": str(ex),
            "message": "REID-00000500",
            "error_key": "exception"
        })


@app.route("/list", methods=["GET", "POST"])
def list_camera_groups():

    try:
        groups = global_variables.db.get_all_groups()
        
        result_groups = groups
        
        return return_response({
            "message": "REID-00000000",
            "object": {
                "groups": result_groups,
                "total": len(result_groups),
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
        group_name = r_dict.get("group_name")
        
        if not group_name:
            return InvalidArgumentException(
                ex="group_name is required",
                error_key="group_name"
            ).to_json()
        
        group_info = global_variables.db.get_group(group_name)
        
        if not group_info:
            return return_response({
                "message": "REID-00000404",
                "error_key": "group_not_found",
                "error": f"Group {group_name} not found"
            })
        
        return return_response({
            "message": "REID-00000000",
            "object": {
                "result": group_info,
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
