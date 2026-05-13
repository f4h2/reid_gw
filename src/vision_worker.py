import logging
import time
import atexit
from multiprocessing import Process
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np

from dto.logger import logger
from global_variables import global_variables
from common_utils import base64_to_embeddings
from obj.qdrant import create_connection, search_batch_vectors, has_collection
from obj.cache import cache, get_camera_lock

def search_batch_vectors_vision(client, hnsw_ef, vectors, limit, query_filter, col):
    collections = col if isinstance(col, list) else [col]
    
    all_results = [[] for _ in range(len(vectors))]
    
    for collection_name in collections:
        try:
            batch_result = search_batch_vectors(
                client=client,
                collection_name=collection_name,
                vectors=vectors,
                limit=limit,
                hnsw_ef=hnsw_ef,
                query_filter=query_filter
            )
            # Aggregate per vector
            for i, res in enumerate(batch_result):
                all_results[i].extend(res)
        except Exception as e:
            logger.error(f"Error searching vision vectors in collection {collection_name}: {str(e)}")
            
    for i in range(len(all_results)):
        all_results[i] = sorted(all_results[i], key=lambda x: float(x.score), reverse=True)[:limit]
        
    return all_results

def process_single_request(item, camera_code):
    try:
        camera_code = item.camera_code
        req = item.request
        req_id = req.id
        bestshot = req.bestshot
        face_mask = req.face_mask
        prob_detect = req.prob_detect

        logger.info(f"Processing vision request: {req_id} from camera {camera_code}")

        vectors = base64_to_embeddings([req.embedding])
        if not vectors or not all(v is not None and len(v) == global_variables.face_dimension for v in vectors):
            logger.warning(f"Invalid embedding or dimension mismatch for request {req_id}. Expected {global_variables.face_dimension}")
            return camera_code, req_id, None

        # 1. Get group name from camera
        group_name = global_variables.db.get_group_by_camera(camera_code)
        if not group_name:
            logger.warning(f"Camera {camera_code} not in any group")
            return camera_code, req_id, None

        # 2. Get group info (collections)
        group_info = global_variables.db.get_group(group_name)
        if not group_info:
            logger.warning(f"Group {group_name} info not found in DB")
            return camera_code, req_id, None

        collection_name = group_info.get("collection_face") or f"{group_name}_face"
        
        # 3. Search in Qdrant
        if not has_collection(global_variables.qdrant_client, collection_name):
            logger.warning(f"Collection {collection_name} not found in Qdrant")
            return camera_code, req_id, None

        result_searchs = search_batch_vectors_vision(
            global_variables.qdrant_client,
            global_variables.default_param_hnsw_construct["hnsw_ef"],
            vectors,
            req.limit,
            query_filter=None,
            col=[collection_name]
        )

        cache_entry = {
            "qdrant": []
        }

        # 4. Format results
        for hit_searchs in result_searchs:
            hits = []
            for hit_search in hit_searchs:
                id_ = hit_search.id
                payload = hit_search.payload
                prob_score = float(hit_search.score)
                user_id = payload.get("user_id")

                # Filter out locked users for the group
                if cache.is_user_locked(user_id, group_name=group_name):
                    continue

                if prob_score >= float(req.threshold):
                    hits.append({
                        "id": req_id,
                        "id_qdrant": id_,
                        "qdrant_payload": payload,
                        "prob": prob_score,
                        "prob_detect": prob_detect,
                        "extra_info": {"info": payload.get("extra_info", {}), "id_db": id_},
                        "created_at": payload.get("created_at"),
                        "bestshot": bestshot,
                        "face_mask": face_mask
                    })

            hits = sorted(hits, key=lambda x: x["prob"], reverse=True)
            cache_entry["qdrant"].extend(hits)

        return camera_code, req_id, cache_entry

    except Exception as e:
        req_id_log = getattr(getattr(item, 'request', None), 'id', 'unknown')
        logger.error(f"[ERROR] processing vision request {req_id_log}: {str(e)}", exc_info=True)
        return None, None, None

def worker_main(shared_queue, shared_cache):
    global qdrant_client
    global_variables.qdrant_client = create_connection(
        host=global_variables.vector_db_host,
        port=global_variables.vector_db_port,
        protocol=global_variables.protocol,
    )

    max_threads = int(global_variables.num_threads_per_worker)
    executor = ThreadPoolExecutor(max_workers=max_threads)

    while True:
        embedding_requests = []
        batch_size = 5
        for _ in range(batch_size):
            try:
                item = shared_queue.get_nowait()
                with global_variables.queue_counter_lock:
                    global_variables.queue_counter.value -= 1
                embedding_requests.append(item)
            except:
                break

        if not embedding_requests:
            time.sleep(0.01)
            continue

        futures = [executor.submit(process_single_request, item, item.camera_code) for item in embedding_requests]

        for future in as_completed(futures):
            camera_code, req_id, cache_entry = future.result()
            if cache_entry is None or req_id is None:
                continue

            req_id_str = str(req_id)
            with get_camera_lock(camera_code):
                cache_of_camera_code = shared_cache.get_session(session_id=camera_code) or {}
                old_data = cache_of_camera_code.get(req_id_str, {"qdrant": []})

                old_data["qdrant"].extend(cache_entry["qdrant"])
                old_data["qdrant"] = sorted(old_data["qdrant"], key=lambda x: x["prob"], reverse=True)

                cache_of_camera_code[req_id_str] = old_data
                shared_cache.set_session(session_id=camera_code, result=cache_of_camera_code, timeout=15*60*60)

        time.sleep(0.01)

def start_vision_workers(num_workers=2):
    processes = []
    from obj.cache import cache
    for i in range(num_workers):
        p = Process(target=worker_main, args=(global_variables.vision_queue, cache))
        p.start()
        processes.append(p)
        logger.info(f"Started vision worker process {i+1} - PID: {p.pid}")

    def cleanup():
        for p in processes:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
        logger.info("All vision worker processes terminated")

    atexit.register(cleanup)
    return processes

NUM_WORKERS = int(global_variables.num_workers)
vision_worker_processes = start_vision_workers(num_workers=NUM_WORKERS)
