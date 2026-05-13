import time
import threading
import requests
from multiprocessing import Process

from common_utils import base64_to_embedding, base64_to_embeddings, validate_embedding
from global_variables import global_variables
from obj.qdrant import search_vectors, has_collection
from obj.cache import cache
from dto.logger import logger


def process_search_results(search_results, id_track, group_name=None):
    results = []
    for hit in search_results:
        user_id = hit.payload.get("user_id")
        # Filter out locked users for the group
        if cache.is_user_locked(user_id, group_name=group_name):
            continue
            
        results.append({
            "id": hit.id,
            "user_id": user_id,
            "id_track": id_track,
            "prob": round(float(hit.score), 6),
            "extra_info": hit.payload.get("extra_info", {}),
            "camera_code": hit.payload.get("camera_code", ""),
            "collection_name": hit.payload.get("collection_name", "")
        })
    return results


def process_task(task_data):
    task_id = task_data.get("task_id")
    
    try:
        embedding_raw = task_data.get("embedding")
        collection_name = task_data.get("collection_name")
        limit = task_data.get("limit", 10)
        id_track = task_data.get("id_track", "")
        threshold = task_data.get("threshold", 0.0)
        callback_url = task_data.get("callback_url", "")
        
        task_data["status"] = "processing"
        global_variables.db.update_task(task_id, task_data)
        
        if not has_collection(global_variables.qdrant_client, collection_name):
            task_data["status"] = "failed"
            task_data["error"] = f"Collection {collection_name} not found"
            global_variables.db.update_task(task_id, task_data)
            return
        
        if isinstance(embedding_raw, list) and len(embedding_raw) > 0:
            if isinstance(embedding_raw[0], str):
                embeddings = base64_to_embeddings(embedding_raw)
            else:
                embeddings = [base64_to_embedding(embedding_raw)]
        else:
            embeddings = [base64_to_embedding(embedding_raw)]
        
        if not embeddings or None in embeddings:
            task_data["status"] = "failed"
            task_data["error"] = "Invalid embedding format"
            global_variables.db.update_task(task_id, task_data)
            return
        
        # Select correct dimension based on collection name
        dim = global_variables.face_dimension
        if "_body" in collection_name:
            dim = global_variables.body_dimension
            
        for emb in embeddings:
            if not validate_embedding(emb, dim):
                task_data["status"] = "failed"
                task_data["error"] = f"Embedding dimension mismatch. Expected {dim}, got {len(emb)}"
                global_variables.db.update_task(task_id, task_data)
                return
        
        score_threshold = threshold if threshold > 0 else None
        
        all_results = []
        
        for embedding in embeddings:
            search_results = search_vectors(
                client=global_variables.qdrant_client,
                collection_name=collection_name,
                query_vector=embedding,
                limit=limit,
                hnsw_ef=global_variables.default_param_hnsw_construct["hnsw_ef"],
                score_threshold=score_threshold
            )
            
            camera_code = task_data.get("camera_code", "")
            group_name = global_variables.db.get_group_by_camera(camera_code)
            results = process_search_results(search_results, id_track, group_name=group_name)
            all_results.extend(results)
        
        all_results.sort(key=lambda x: x["prob"], reverse=True)
        final_results = all_results[:limit]
        
        task_data["status"] = "completed"
        task_data["results"] = final_results
        task_data["total"] = len(final_results)
        task_data["completed_at"] = time.time()
        global_variables.db.update_task(task_id, task_data)
        
        logger.info(f"Completed async task {task_id}, results: {len(final_results)}")
        
        if callback_url:
            try:
                requests.post(callback_url, json=task_data, timeout=10)
            except Exception as e:
                logger.warning(f"Failed to send callback for task {task_id}: {str(e)}")
        
    except Exception as ex:
        logger.error(f"Error processing task {task_id}: {str(ex)}")
        task_data["status"] = "failed"
        task_data["error"] = str(ex)
        global_variables.db.update_task(task_id, task_data)


def worker_loop():

    logger.info("Starting async query worker...")
    
    while True:
        try:
            # Get task from queue with timeout
            task_data = global_variables.query_queue.get(timeout=1)
            process_task(task_data)
        except Exception as e:
            # Queue is empty or timeout, continue
            continue


def start_workers(num_workers=None):
    """Start worker processes"""
    if num_workers is None:
        num_workers = global_variables.num_workers
    
    processes = []
    for i in range(num_workers):
        p = Process(target=worker_loop, daemon=True)
        p.start()
        processes.append(p)
        logger.info(f"Started worker process {i + 1}")
    
    return processes


def start_worker_threads(num_threads=None):
    """Start worker threads (alternative to processes)"""
    if num_threads is None:
        num_threads = global_variables.num_threads_per_worker
    
    threads = []
    for i in range(num_threads):
        t = threading.Thread(target=worker_loop, daemon=True)
        t.start()
        threads.append(t)
        logger.info(f"Started worker thread {i + 1}")
    
    return threads
