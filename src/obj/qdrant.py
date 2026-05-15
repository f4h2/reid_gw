import logging
from dto.logger import logger
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, HnswConfigDiff,
    PointStruct, SearchParams, Batch,
    PointIdsList, SearchRequest, Filter, FieldCondition, MatchValue,
    QueryRequest
)


def create_connection(host, port, protocol):
    """Create connection to Qdrant"""
    print(f"\nCreate connection to Qdrant: {host}:{port} ({protocol})")
    
    if protocol == 'grpc':
        client = QdrantClient(host, grpc_port=port, prefer_grpc=True, timeout=30.0)
    else:
        client = QdrantClient(host, port=port, timeout=30.0)
    
    return client


def get_distance_type(distance_str):
    """Convert string to Distance enum"""
    if distance_str == "EUCLID":
        return Distance.EUCLID
    elif distance_str == "DOT":
        return Distance.DOT
    else:
        return Distance.COSINE


def create_collection(client, name, distance_type, dim, hnsw_config, shards_num=6):
    """Create a new collection in Qdrant"""
    try:
        distance = get_distance_type(distance_type)
        
        return client.recreate_collection(
            collection_name=name,
            vectors_config=VectorParams(
                size=dim,
                distance=distance,
                hnsw_config=HnswConfigDiff(
                    m=hnsw_config["m"],
                    ef_construct=hnsw_config["ef_construct"],
                    on_disk=hnsw_config.get("on_disk", False)
                )
            ),
            shard_number=shards_num,
            replication_factor=2,
            on_disk_payload=False,
        )
    except Exception as e:
        logger.error(f"Error creating collection: {str(e)}")
        return None


def has_collection(client, collection_name):
    """Check if collection exists"""
    try:
        client.get_collection(collection_name=collection_name)
        return True
    except:
        return False


def delete_collection(client, collection_name):
    """Delete a collection"""
    return client.delete_collection(collection_name=collection_name)


def get_collections(client):
    """Get all collections"""
    return [collection.name for collection in client.get_collections().collections]


def info_collection(client, collection_name):
    """Get collection info"""
    try:
        info = client.get_collection(collection_name=collection_name)
        status = 1 if info.status == "green" else 0
        distance = str(info.config.params.vectors.distance)
        return {
            "collection": collection_name,
            "status": status,
            "distance": distance,
            "count": info.points_count
        }
    except Exception as e:
        logger.error(f"Error getting collection info for {collection_name}: {str(e)}")
        return {}


def get_doc_count(client, collection_name):
    """Get document count in collection"""
    try:
        return client.count(collection_name=collection_name, exact=False).count
    except:
        return 0


def get_next_id(client, collection_name):
    """Get next available ID for sequential numbering (1 to N)"""
    try:
        count = get_doc_count(client, collection_name)
        return count + 1
    except:
        return 1


def insert_vector(client, collection_name, point_id, vector, payload):
    """Insert single vector"""
    try:
        result = client.upsert(
            collection_name=collection_name,
            points=[
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=payload
                )
            ],
            ordering='strong'
        )
        return result.status.name == "COMPLETED"
    except Exception as e:
        logger.error(f"Error inserting vector: {str(e)}")
        return False


def insert_batch(client, collection_name, ids, payloads, vectors):
    """Insert batch of vectors"""
    try:
        result = client.upsert(
            collection_name=collection_name,
            points=Batch(ids=ids, payloads=payloads, vectors=vectors),
            ordering='strong'
        )
        return result.status.name == "COMPLETED"
    except Exception as e:
        logger.error(f"Error inserting batch: {str(e)}")
        return False


def delete_vectors(client, collection_name, point_ids):
    """Delete vectors by IDs"""
    try:
        result = client.delete(
            collection_name=collection_name,
            points_selector=PointIdsList(points=point_ids),
        )
        print(f"delete success_qdrant : {result.json()}")

        return result.status == 'completed'
    except Exception as e:
        logger.error(f"Error deleting vectors: {str(e)}")
        return False


def delete_by_payload(client, collection_name, key, value):
    """Delete vectors by filtering a payload key"""
    try:
        query_filter = Filter(
            must=[
                FieldCondition(
                    key=key,
                    match=MatchValue(value=value)
                )
            ]
        )
        result = client.delete(
            collection_name=collection_name,
            points_selector=query_filter,
        )
        return result.status == 'completed'
    except Exception as e:
        logger.error(f"Error deleting by payload: {str(e)}")
        return False

from qdrant_client.models import Filter, FieldCondition, MatchAny

def delete_by_batch_payload(client, collection_name, key, values):
    try:
        query_filter = Filter(
            must=[
                FieldCondition(
                    key=key,
                    match=MatchAny(any=values)
                )
            ]
        )

        result = client.delete(
            collection_name=collection_name,
            points_selector=query_filter,
        )

        return result.status == 'completed'

    except Exception as e:
        logger.error(f"Error deleting by payload: {str(e)}")
        return False


def update_payload_by_filter(client, collection_name, key, value, payload):
    """Update payload for points matching a filter"""
    try:
        query_filter = Filter(
            must=[
                FieldCondition(
                    key=key,
                    match=MatchValue(value=value)
                )
            ]
        )
        result = client.set_payload(
            collection_name=collection_name,
            payload=payload,
            points_selector=query_filter,
            ordering='strong'
        )
        return result.status == 'completed'
    except Exception as e:
        logger.error(f"Error updating payload: {str(e)}")
        return False


def retrieve_vectors(client, collection_name, point_ids):
    """Retrieve vectors by IDs"""
    try:
        points = client.retrieve(
            collection_name=collection_name,
            ids=point_ids,
            with_vectors=True,
            with_payload=True
        )
        return [{"id": p.id, "payload": p.payload, "vector": p.vector} for p in points]
    except Exception as e:
        logger.error(f"Error retrieving vectors: {str(e)}")
        return []


def retrieve_by_payload(client, collection_name, key, value, limit=10000):
    """Retrieve vectors by filtering a payload key"""
    try:
        query_filter = Filter(
            must=[
                FieldCondition(
                    key=key,
                    match=MatchValue(value=value)
                )
            ]
        )
        
        scroll_results = client.scroll(
            collection_name=collection_name,
            scroll_filter=query_filter,
            limit=limit,
            with_payload=True,
            with_vectors=True
        )
        
        points = [{"id": item.id, "payload": item.payload, "vector": item.vector} for item in scroll_results[0]]
        return points
    except Exception as e:
        logger.error(f"Error retrieving by payload: {str(e)}")
        return []


def scroll_collection(client, collection_name, limit=100, offset=None):
    """Scroll through collection to get all points"""
    try:
        scroll_results = client.scroll(
            collection_name=collection_name,
            offset=offset,
            limit=limit,
            with_payload=True
        )
        points = [{"id": item.id, "payload": item.payload} for item in scroll_results[0]]
        next_offset = scroll_results[1]
        return {"points": points, "next_offset": next_offset}
    except Exception as e:
        logger.error(f"Error scrolling collection: {str(e)}")
        return {"points": [], "next_offset": None}


def get_points_by_name(client, collection_name, target_name, limit=100):
    try:
        query_filter = Filter(
            must=[
                FieldCondition(
                    key="extra_info.name",
                    match=MatchValue(value=target_name)
                )
            ]
        )
        
        scroll_results = client.scroll(
            collection_name=collection_name,
            scroll_filter=query_filter,
            limit=limit,
            with_payload=True,
            with_vectors=False
        )
        
        points = [{"id": item.id, "payload": item.payload} for item in scroll_results[0]]
        return points
    except Exception as e:
        logger.error(f"Error getting points by name: {str(e)}")
        return []


def search_vectors(client, collection_name, query_vector, limit, hnsw_ef, score_threshold=None, with_vectors=False):
    try:
        if hasattr(client, 'query_points'):
            response = client.query_points(
                collection_name=collection_name,
                query=query_vector,
                limit=limit,
                search_params=SearchParams(hnsw_ef=hnsw_ef, exact=False),
                with_payload=True,
                with_vectors=with_vectors,
                score_threshold=score_threshold
            )
            return response.points
        else:
            return client.search(
                collection_name=collection_name,
                query_vector=query_vector,
                limit=limit,
                search_params=SearchParams(hnsw_ef=hnsw_ef, exact=False),
                with_payload=True,
                with_vectors=with_vectors,
                score_threshold=score_threshold
            )
    except Exception as e:
        logger.error(f"Error searching vectors: {str(e)}")
        return []


def search_batch_vectors(client, collection_name, vectors, limit, hnsw_ef, score_threshold=None, query_filter=None):
    """Search batch of vectors"""
    try:
        if hasattr(client, 'query_batch_points'):
            search_queries = [
                QueryRequest(
                    query=vector,
                    params=SearchParams(hnsw_ef=hnsw_ef, exact=False),
                    limit=limit,
                    filter=query_filter,
                    with_payload=True,
                    with_vector=False,
                    score_threshold=score_threshold
                ) for vector in vectors
            ]
            responses = client.query_batch_points(
                collection_name=collection_name,
                requests=search_queries
            )
            return [resp.points for resp in responses]
        else:
            search_queries = [
                SearchRequest(
                    vector=vector,
                    params=SearchParams(hnsw_ef=hnsw_ef, exact=False),
                    limit=limit,
                    filter=query_filter,
                    with_payload=True,
                    with_vector=False,
                    score_threshold=score_threshold
                ) for vector in vectors
            ]
            return client.search_batch(
                collection_name=collection_name,
                requests=search_queries
            )
    except Exception as e:
        logger.error(f"Error searching batch vectors: {str(e)}")
        return []


def search_in_group(client, collection_name, vectors, limit, hnsw_ef, score_threshold=None):
    """Search vectors within a specific group (collection)"""
    results = []
    for vector in vectors:
        search_result = search_vectors(
            client=client,
            collection_name=collection_name,
            query_vector=vector,
            limit=limit,
            hnsw_ef=hnsw_ef,
            score_threshold=score_threshold
        )
        results.append(search_result)
    return results


def get_all_ids_in_collection(client, collection_name, limit=10000):
    """Get all point IDs in a collection"""
    all_ids = []
    offset = None
    
    while True:
        result = scroll_collection(client, collection_name, limit=min(limit, 1000), offset=offset)
        points = result["points"]
        offset = result["next_offset"]
        
        all_ids.extend([p["id"] for p in points])
        
        if offset is None or len(all_ids) >= limit:
            break
    
    return all_ids[:limit]
