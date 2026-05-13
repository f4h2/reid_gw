import json
import uuid
import time
from concurrent.futures import ThreadPoolExecutor
import flask
from flask import request

from common_utils import (
    return_response, base64_to_embedding, base64_to_embeddings,
    validate_embedding, merge_and_sort_results
)
from global_variables import global_variables
from obj.qdrant import search_vectors, search_batch_vectors, has_collection, get_points_by_name
from dto.request import QueryRequest, QueryAsyncRequest, InvalidArgumentException, VisionAsyncRequest, VisionItem
from obj.cache import cache
from dto.logger import logger

app = flask.Blueprint("query", __name__)


def get_group_from_camera(camera_code):
    return global_variables.db.get_group_by_camera(camera_code)


def process_search_results(search_results, group_name):
    results = []
    for hit in search_results:
        user_id = hit.payload.get("user_id")
        if cache.is_user_locked(user_id, group_name=group_name):
            continue
            
        results.append({
            "id": hit.id,
            "user_id": user_id,
            "prob": round(float(hit.score), 6),
            "extra_info": hit.payload.get("extra_info", {}),
            "camera_code": hit.payload.get("camera_code", ""),
            "collection_name": hit.payload.get("collection_name", "")
        })
    return results


@app.route("/sync", methods=["POST"])
def search_sync_by_embedding():

    try:
        req = QueryRequest(request)
        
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
                "error": f"Group {group_name} not found"
            })
        
        collection_name = group_info.get("collection_face")
        if not collection_name or not has_collection(global_variables.qdrant_client, collection_name):
            return return_response({
                "message": "REID-00000404",
                "error_key": "collection_not_found",
                "error": f"Face collection for group {group_name} not found"
            })
        
        if isinstance(req.embedding, list) and len(req.embedding) > 0:
            if isinstance(req.embedding[0], str):
                embeddings = base64_to_embeddings(req.embedding)
            else:
                embeddings = [base64_to_embedding(req.embedding)]
        else:
            embeddings = [base64_to_embedding(req.embedding)]
        
        if not embeddings or None in embeddings:
            return InvalidArgumentException(
                ex="Invalid embedding format",
                error_key="embedding"
            ).to_json()
        
        # Validate dimensions
        for emb in embeddings:
            if not validate_embedding(emb, global_variables.face_dimension):
                return InvalidArgumentException(
                    ex=f"Embedding dimension mismatch. Expected {global_variables.face_dimension}",
                    error_key="embedding_dimension"
                ).to_json()
        
        score_threshold = req.threshold if req.threshold > 0 else None
        
        all_results = []
        for embedding in embeddings:
            search_results = search_vectors(
                client=global_variables.qdrant_client,
                collection_name=collection_name,
                query_vector=embedding,
                limit=req.limit,
                hnsw_ef=global_variables.default_param_hnsw_construct["hnsw_ef"],
                score_threshold=score_threshold
            )
            
            results = process_search_results(search_results, group_name)
            
            results.sort(key=lambda x: x["prob"], reverse=True)
            all_results.append(results[:req.limit])
        
        logger.info(f"Query sync: camera={req.camera_code}, collection={collection_name}, limit={req.limit}, results_groups={len(all_results)}")
        
        return return_response({
            "message": "REID-00000000",
            "object": {
                "collection_name": collection_name,
                "results": all_results,
                "total": sum(len(r) for r in all_results),
                "msg": "success"
            }
        })
        
    except Exception as ex:
        logger.error(f"Error in sync query: {str(ex)}")
        return return_response({
            "error": str(ex),
            "message": "REID-00000500",
            "error_key": "exception"
        })


@app.route("/async", methods=["POST"])
def search_async_by_embedding():

    try:
        req = QueryAsyncRequest(request)
        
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
                "error": f"Group {group_name} not found"
            })
        
        collection_name = group_info.get("collection_face")
        
        task_id = str(uuid.uuid4())
        
        task_data = {
            "task_id": task_id,
            "embedding": req.embedding,
            "camera_code": req.camera_code,
            "collection_name": collection_name,
            "limit": req.limit,
            "threshold": req.threshold,
            "callback_url": req.callback_url,
            "created_at": time.time(),
            "status": "queued"
        }
        
        global_variables.db.create_task(task_id, task_data, expire_seconds=3600)
        
        try:
            global_variables.query_queue.put_nowait(task_data)
            logger.info(f"Queued async query task {task_id}")
        except Exception as e:
            logger.error(f"Queue full, processing synchronously: {str(e)}")
            return search_sync_by_embedding()
        
        return return_response({
            "message": "REID-00000000",
            "object": {
                "task_id": task_id,
                "status": "queued",
                "msg": "Task queued for processing"
            }
        })
        
    except Exception as ex:
        logger.error(f"Error in async query: {str(ex)}")
        return return_response({
            "error": str(ex),
            "message": "REID-00000500",
            "error_key": "exception"
        })


@app.route("/result/<task_id>", methods=["GET"])
def search_async_by_embedding_result(task_id):

    try:
        task_data = global_variables.db.get_task(task_id)
        
        if not task_data:
            return return_response({
                "message": "REID-00000404",
                "error_key": "task_not_found",
                "error": f"Task {task_id} not found or expired"
            })
        
        return return_response({
            "message": "REID-00000000",
            "object": task_data
        })
        
    except Exception as ex:
        logger.error(f"Error getting task result: {str(ex)}")
        return return_response({
            "error": str(ex),
            "message": "REID-00000500",
            "error_key": "exception"
        })


@app.route("/batch", methods=["POST"])
def query_batch():

    try:
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        
        embeddings_b64 = r_dict.get("embeddings", [])
        camera_code = r_dict.get("camera_code")
        limit = r_dict.get("limit", 10)
        threshold = r_dict.get("threshold", 0.0)
        
        if not embeddings_b64 or not isinstance(embeddings_b64, list):
            return InvalidArgumentException(
                ex="embeddings is required and must be a list",
                error_key="embeddings"
            ).to_json()
        
        if not camera_code:
            return InvalidArgumentException(
                ex="camera_code is required",
                error_key="camera_code"
            ).to_json()
        
        group_name = get_group_from_camera(camera_code)
        if not group_name:
            return return_response({
                "message": "REID-00000404",
                "error_key": "camera_not_in_group",
                "error": f"Camera {camera_code} is not registered in any group"
            })
            
        group_info = global_variables.db.get_group(group_name)
        if not group_info:
            return return_response({
                "message": "REID-00000404",
                "error_key": "group_not_found",
                "error": f"Group {group_name} not found"
            })
        
        collection_name = group_info.get("collection_face")
        if not collection_name or not has_collection(global_variables.qdrant_client, collection_name):
            return return_response({
                "message": "REID-00000404",
                "error_key": "collection_not_found",
                "error": f"Face collection for group {group_name} not found"
            })
        
        embeddings = base64_to_embeddings(embeddings_b64)
        if not embeddings:
            return InvalidArgumentException(
                ex="Invalid embedding format",
                error_key="embeddings"
            ).to_json()
        
        score_threshold = threshold if threshold > 0 else None
        batch_results = search_batch_vectors(
            client=global_variables.qdrant_client,
            collection_name=collection_name,
            vectors=embeddings,
            limit=limit,
            hnsw_ef=global_variables.default_param_hnsw_construct["hnsw_ef"],
            score_threshold=score_threshold
        )
        
        all_batch_results = []
        for search_results in batch_results:
            results = process_search_results(search_results, group_name)
            results.sort(key=lambda x: x["prob"], reverse=True)
            all_batch_results.append(results[:limit])
        
        logger.info(f"Batch query: camera={camera_code}, collection_name={collection_name}, embeddings={len(embeddings)}, results_groups={len(all_batch_results)}")
        
        return return_response({
            "message": "REID-00000000",
            "object": {
                "collection_name": collection_name,
                "results": all_batch_results,
                "total": sum(len(r) for r in all_batch_results),
                "msg": "success"
            }
        })
        
    except Exception as ex:
        logger.error(f"Error in batch query: {str(ex)}")
        return return_response({
            "error": str(ex),
            "message": "REID-00000500",
            "error_key": "exception"
        })


@app.route("/async-camera-code", methods=["POST"])
def search_vision_async():
    try:
        req = VisionAsyncRequest(request)
        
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
            
        item = VisionItem(camera_code=req.camera_code, request=req)
        
        try:
            global_variables.vision_queue.put_nowait(item)
            with global_variables.queue_counter_lock:
                global_variables.queue_counter.value += 1
            logger.info(f"Queued vision async task {req.id}")
        except Exception as e:
            logger.error(f"Vision queue full or error: {str(e)}")
            
            return return_response({
                "message": "REID-00000500",
                "error_key": "queue_full",
                "error": "System is busy, please try again later"
            })
            
        return return_response({
            "message": "REID-00000000",
            "object": {
                "id": req.id,
                "camera_code": req.camera_code,
                "msg": "Task queued for vision processing"
            }
        })
    except Exception as ex:
        logger.error(f"Error in vision async query: {str(ex)}")
        return return_response({
            "error": str(ex),
            "message": "REID-00000500",
            "error_key": "exception"
        })


@app.route("/async-camera-code-result", methods=["GET"])
def get_vision_result():
    try:
        from obj.cache import cache
        camera_code = request.json.get("camera_code")
        cache_of_camera_code = cache.get_session(session_id=camera_code)
        if not cache_of_camera_code:
            return return_response({
                "message": "REID-00000404",
                "error_key": "not_found",
                "error": "No results found for this camera code"
            })

        cache.delete_session(session_id=camera_code)

        return return_response({
            "message": "REID-00000000",
            "object": {
                "camera_code": camera_code,
                "results": cache_of_camera_code
            }
        })
    except Exception as ex:
        logger.error(f"Error fetching vision result: {str(ex)}")
        return return_response({
            "error": str(ex),
            "message": "REID-00000500",
            "error_key": "exception"
        })


@app.route("/search-by-name", methods=["POST"])
def search_by_name_api():
    try:
        r_dict = request.json
        camera_code = r_dict.get("camera_code")
        name = r_dict.get("name")
        limit = r_dict.get("limit", 100)
        
        if not name or not camera_code:
            return InvalidArgumentException(
                ex="name and camera_code are required",
                error_key="missing_parameters"
            ).to_json()
            
        group_name = get_group_from_camera(camera_code)
        if not group_name:
            return return_response({
                "message": "REID-00000404",
                "error_key": "camera_not_in_group",
                "error": f"Camera {camera_code} is not registered in any group"
            })
            
        group_info = global_variables.db.get_group(group_name)
        if not group_info:
            return return_response({
                "message": "REID-00000404",
                "error_key": "group_not_found",
                "error": f"Group {group_name} not found"
            })
        
        collection_name = group_info.get("collection_face")
        if not collection_name or not has_collection(global_variables.qdrant_client, collection_name):
            return return_response({
                "message": "REID-00000404",
                "error_key": "collection_not_found",
                "error": f"Face collection for group {group_name} not found"
            })
            
        points = get_points_by_name(
            client=global_variables.qdrant_client, 
            collection_name=collection_name, 
            target_name=name,
            limit=limit
        )
        
        # Filter out locked users
        filtered_points = []
        for point in points:
            # point is likely a dict or has a payload attribute depending on get_points_by_name implementation
            # Check for payload.user_id
            payload = getattr(point, "payload", {}) if hasattr(point, "payload") else point.get("payload", {})
            user_id = payload.get("user_id")
            
            if not cache.is_user_locked(user_id, group_name=group_name):
                filtered_points.append(point)
        
        return return_response({
            "message": "REID-00000000",
            "object": {
                "total": len(filtered_points),
                "results": filtered_points
            }
        })
        
    except Exception as ex:
        logger.error(f"Error in search_by_name_api: {str(ex)}")
        return return_response({
            "error": str(ex),
            "message": "REID-00000500",
            "error_key": "exception"
        })
