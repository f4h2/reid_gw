import base64
import datetime
import json
import numpy as np
from numpy.linalg import norm
from flask import Response
from dto.logger import logger


def return_response(response_result):

    from global_variables import global_variables
    
    if response_result.get("message") == "REID-00000000":
        status = 200
    elif response_result.get("message") == "REID-00000404":
        status = 404
    elif response_result.get("message") == "REID-00010400":
        status = 400
    elif response_result.get("message") == "REID-00000500":
        status = 500
    elif response_result.get("message") == "REID-00010004":
        status = 408
    elif response_result.get("message") == "REID-00010501":
        status = 400
    elif response_result.get("message") == "REID-00011401":
        status = 401
    else:
        status = 500

    if response_result.get("statusCode") is not None:
        response_result["statusCode"] = status

    if status == 400:
        response_result["status"] = "Bad request"
    elif status == 404:
        response_result["status"] = "Not Found"
    elif status == 401:
        response_result["status"] = "UNAUTHORIZED"
    elif status == 408:
        response_result["status"] = "Request Time-out"
    elif status == 500:
        response_result["status"] = "Internal Server Error"

    if status != 200:
        error_msg = response_result.get("error")
        error_msg_list = response_result.get("errors")
        if error_msg is not None:
            error_msg = "{}: {}".format(datetime.datetime.now(), error_msg)
            response_result["error"] = error_msg
        if error_msg_list is not None and isinstance(error_msg_list, list):
            new_error_msg_list = []
            for error_m in error_msg_list:
                new_error_msg_list.append("{}: {}".format(
                    datetime.datetime.now(), error_m))
            response_result["errors"] = new_error_msg_list
            response_result["statusCode"] = status

    response_result["server_version"] = global_variables.APP_VERSION
    response_result = json.dumps(response_result)
    server_response = Response(
        response_result,
        status=status,
        mimetype="application/json"
    )
    return server_response


def base64_to_embedding(base64_str):
    try:
        img_data = base64.decodebytes(base64_str.encode("UTF-8"))
        np_array = np.frombuffer(img_data, dtype=np.float32)
        return np_array.tolist()
    except Exception as e:
        logger.error(f"Error decoding base64 to embedding: {str(e)}")
        return None


def base64_to_embeddings(base64_strings):
    result = []
    for s in base64_strings:
        emb = base64_to_embedding(s)
        if emb is not None:
            result.append(emb)
    return result


def embedding_to_base64(embedding):
    """Convert embedding (list or numpy array) to base64 string"""
    try:
        np_array = np.array(embedding, dtype=np.float32)
        return base64.b64encode(np_array.tobytes()).decode("UTF-8")
    except Exception as e:
        logger.error(f"Error encoding embedding to base64: {str(e)}")
        return None


def cosine_similarity(vec1, vec2):
    """Compute cosine similarity between two vectors"""
    vec1 = np.array(vec1)
    vec2 = np.array(vec2)
    return np.dot(vec1, vec2) / (norm(vec1) * norm(vec2))


def normalize_vector(vec):
    """Normalize vector to unit length"""
    vec = np.array(vec)
    return (vec / norm(vec)).tolist()


def merge_and_sort_results(results_list, limit):
    """
    Merge multiple result lists and sort by prob (descending)
    """
    merged = []
    for results in results_list:
        merged.extend(results)
    
    # Sort by prob descending
    merged.sort(key=lambda x: x.get("prob", 0), reverse=True)
    
    # Return top-k
    return merged[:limit]


def validate_embedding(embedding, expected_dim):
    """Validate embedding dimension"""
    if embedding is None:
        return False
    if isinstance(embedding, list):
        return len(embedding) == expected_dim
    return False
