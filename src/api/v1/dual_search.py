import flask
import numpy as np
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


def similarity_camera(embedding_profile,
                      embedding_camera,
                      rate=None):
    if rate is None:
        rate = [0.8, 0.2]

    def normalize_convex(x, gamma=3, gamma2=0.4):
        if x <= 0.35:
            return 0.5 * (x / 0.35) ** gamma
        else:
            return 0.5 + 0.5 * ((x - 0.35) / 0.35) ** gamma2

    profile_emb = np.array(embedding_profile).astype(np.float32)
    cctv_emb = np.array(embedding_camera).astype(np.float32)

    profile_norm = profile_emb / (np.linalg.norm(profile_emb) + 1e-10)
    cctv_norm = cctv_emb / (np.linalg.norm(cctv_emb) + 1e-10)
    cosine_sim = np.dot(profile_norm, cctv_norm)

    euclidean_dist = np.linalg.norm(profile_emb - cctv_emb)
    euclidean_sim = max(0.0, 1.0 - euclidean_dist / 1.15)

    combined = rate[0] * cosine_sim + rate[1] * euclidean_sim

    boosted = normalize_convex(combined)

    return float(np.clip(boosted, 0.0, 0.97))


SIMILARITY_RATE = [
    float(x) for x in global_variables.similarity_rate.split(",")
]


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
                    raw_face_hits = search_vectors(
                        client=global_variables.qdrant_client,
                        collection_name=col_face,
                        query_vector=face_emb,
                        limit=req.limit,
                        hnsw_ef=global_variables.default_param_hnsw_construct["hnsw_ef"],
                        score_threshold=0.0, # Get all potential candidates
                        with_vectors=True
                    )
                    
                    query_vec = np.array(face_emb, dtype=np.float32)
                    for hit in raw_face_hits:
                        hit_vec = np.array(hit.vector, dtype=np.float32) if hit.vector else None
                        custom_score = similarity_camera(query_vec, hit_vec, rate=SIMILARITY_RATE)
                        if custom_score >= float(req.face_threshold):
                            hit.score = custom_score
                            face_hits.append(hit)
            else:
                logger.warning(f"Invalid face embedding for camera {req.camera_code}")

        # 2. Search Body if embedding provided
        body_hits = []
        if req.body_embedding:
            body_emb = base64_to_embedding(req.body_embedding)
            if body_emb and validate_embedding(body_emb, global_variables.body_dimension):
                if has_collection(global_variables.qdrant_client, col_body):
                    raw_body_hits = search_vectors(
                        client=global_variables.qdrant_client,
                        collection_name=col_body,
                        query_vector=body_emb,
                        limit=req.limit,
                        hnsw_ef=global_variables.default_param_hnsw_construct["hnsw_ef"],
                        score_threshold=0.0, # Get all potential candidates
                        with_vectors=True
                    )
                    
                    query_vec = np.array(body_emb, dtype=np.float32)
                    for hit in raw_body_hits:
                        hit_vec = np.array(hit.vector, dtype=np.float32) if hit.vector else None
                        custom_score = similarity_camera(query_vec, hit_vec, rate=SIMILARITY_RATE)
                        if custom_score >= float(req.body_threshold):
                            hit.score = custom_score
                            body_hits.append(hit)
            else:
                logger.warning(f"Invalid body embedding for camera {req.camera_code}")

        face_hits = [h for h in face_hits if not cache.is_user_locked(h.payload.get("user_id"), group_name)]
        body_hits = [h for h in body_hits if not cache.is_user_locked(h.payload.get("user_id"), group_name)]

        # Sort by score after custom calculation
        face_hits.sort(key=lambda x: x.score, reverse=True)
        body_hits.sort(key=lambda x: x.score, reverse=True)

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
