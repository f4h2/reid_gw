import json
import flask
from flask import request

from common_utils import (
    return_response, base64_to_embedding, validate_embedding
)
from global_variables import global_variables
from obj.qdrant import search_vectors, has_collection
from dto.request import DualQueryRequest, InvalidArgumentException
from obj.cache import cache
from dto.logger import logger

app = flask.Blueprint("dual_search", __name__)


def get_group_from_camera(camera_code):
    return global_variables.db.get_group_by_camera(camera_code)


@app.route("/sync", methods=["POST"])
def dual_search_sync():
    try:
        req = DualQueryRequest(request)
        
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
                "error": f"Group {group_name} not found"
            })
            
        col_face = group_info.get("collection_face")
        col_body = group_info.get("collection_body")
        
        # 1. Search Face if embedding provided
        face_hits = []
        if req.face_embedding:
            face_emb = base64_to_embedding(req.face_embedding)
            if face_emb and validate_embedding(face_emb, global_variables.face_dimension):
                if has_collection(global_variables.qdrant_client, col_face):
                    face_hits = search_vectors(
                        client=global_variables.qdrant_client,
                        collection_name=col_face,
                        query_vector=face_emb,
                        limit=req.limit,
                        hnsw_ef=global_variables.default_param_hnsw_construct["hnsw_ef"],
                        score_threshold=req.face_threshold
                    )
            else:
                logger.warning(f"Invalid face embedding for camera {req.camera_code}")

        # 2. Search Body if embedding provided
        body_hits = []
        if req.body_embedding:
            body_emb = base64_to_embedding(req.body_embedding)
            if body_emb and validate_embedding(body_emb, global_variables.body_dimension):
                if has_collection(global_variables.qdrant_client, col_body):
                    body_hits = search_vectors(
                        client=global_variables.qdrant_client,
                        collection_name=col_body,
                        query_vector=body_emb,
                        limit=req.limit,
                        hnsw_ef=global_variables.default_param_hnsw_construct["hnsw_ef"],
                        score_threshold=req.body_threshold
                    )
            else:
                logger.warning(f"Invalid body embedding for camera {req.camera_code}")

        face_hits = [h for h in face_hits if not cache.is_user_locked(h.payload.get("user_id"), group_name)]
        body_hits = [h for h in body_hits if not cache.is_user_locked(h.payload.get("user_id"), group_name)]

        top_face_user = face_hits[0].payload.get("user_id") if face_hits else None
        top_body_user = body_hits[0].payload.get("user_id") if body_hits else None
        
        match_user_id = None
        if top_face_user:
            match_user_id = top_face_user
        elif top_body_user:
            match_user_id = top_body_user
            
        # 5. Collect all points for match_user_id (list theo value, key theo user id)
        final_points = []
        if match_user_id:
            for h in face_hits:
                if h.payload.get("user_id") == match_user_id:
                    final_points.append({
                        "id": h.id,
                        "type": "face",
                        "user_id": match_user_id,
                        "prob": round(float(h.score), 6),
                        "extra_info": h.payload.get("extra_info", {}),
                        "camera_code": h.payload.get("camera_code", "")
                    })
            # Collect body points for this user
            for h in body_hits:
                if h.payload.get("user_id") == match_user_id:
                    final_points.append({
                        "id": h.id,
                        "type": "body",
                        "user_id": match_user_id,
                        "prob": round(float(h.score), 6),
                        "extra_info": h.payload.get("extra_info", {}),
                        "camera_code": h.payload.get("camera_code", "")
                    })
            
        logger.info(f"Dual search: camera={req.camera_code}, match={match_user_id}, points={len(final_points)}")
        
        return return_response({
            "message": "REID-00000000",
            "object": {
                "group_name": group_name,
                "collection_face": col_face,
                "collection_body": col_body,
                "match_user_id": match_user_id,
                "results": {match_user_id: final_points} if match_user_id else {},
                "total": len(final_points),
                "msg": "success"
            }
        })
        
    except Exception as ex:
        logger.error(f"Error in dual search: {str(ex)}")
        return return_response({
            "error": str(ex),
            "message": "REID-00000500",
            "error_key": "exception"
        })
