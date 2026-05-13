import sys
import os
import json
import base64
import numpy as np
from flask import Flask

# Add src to path
sys.path.append(os.path.abspath('src'))

from global_variables import global_variables
from api.v1.camera_groups import create_camera_group
from api.v1.users import register_user

def get_dummy_embedding(dim):
    return base64.b64encode(np.random.rand(dim).astype(np.float32).tobytes()).decode('utf-8')

def verify_dimensions():
    print(f"Global Settings - Face: {global_variables.face_dimension}, Body: {global_variables.body_dimension}")
    
    group_name = "test_dims_group"
    camera_code = "cam_dims_001"
    
    # 1. Create Group
    print(f"\nCreating group {group_name}...")
    app = Flask(__name__)
    if global_variables.db.group_exists(group_name):
        global_variables.db.delete_group(group_name)
        
    with app.test_request_context(method='POST', data=json.dumps({"group_name": group_name, "cameras": [camera_code]})):
        res = create_camera_group()
        print(f"Create group result: {res.data.decode()}")

    # 2. Check Qdrant collection dimensions
    print("\nChecking Qdrant collection info...")
    face_col = f"{group_name}_face"
    body_col = f"{group_name}_body"
    
    face_info = global_variables.qdrant_client.get_collection(face_col)
    body_info = global_variables.qdrant_client.get_collection(body_col)
    
    print(f"Collection {face_col} dimension: {face_info.config.params.vectors.size}")
    print(f"Collection {body_col} dimension: {body_info.config.params.vectors.size}")
    
    assert face_info.config.params.vectors.size == 512
    assert body_info.config.params.vectors.size == 1024
    print("Dimension check PASSED")

    # 3. Test Registration with CORRECT dimensions
    print("\nTesting registration with correct dimensions (512 face, 1024 body)...")
    payload_ok = {
        "id": "user_dims_ok",
        "camera_code": camera_code,
        "face_embedding": get_dummy_embedding(512),
        "body_embeddings": [get_dummy_embedding(1024)]
    }
    with app.test_request_context(method='POST', data=json.dumps(payload_ok), content_type='application/json'):
        res = register_user()
        print(f"Registration (OK) result: {res.data.decode()}")
        assert res.status_code == 200

    # 4. Test Registration with INCORRECT face dimension
    print("\nTesting registration with incorrect face dimension (1024 instead of 512)...")
    payload_bad_face = {
        "id": "user_dims_bad_face",
        "camera_code": camera_code,
        "face_embedding": get_dummy_embedding(1024),
        "body_embeddings": [get_dummy_embedding(1024)]
    }
    with app.test_request_context(method='POST', data=json.dumps(payload_bad_face), content_type='application/json'):
        res = register_user()
        print(f"Registration (Bad Face) result: {res.data.decode()}")
        assert res.status_code == 400

    # 5. Test Registration with INCORRECT body dimension
    print("\nTesting registration with incorrect body dimension (512 instead of 1024)...")
    payload_bad_body = {
        "id": "user_dims_bad_body",
        "camera_code": camera_code,
        "face_embedding": get_dummy_embedding(512),
        "body_embeddings": [get_dummy_embedding(512)]
    }
    with app.test_request_context(method='POST', data=json.dumps(payload_bad_body), content_type='application/json'):
        res = register_user()
        print(f"Registration (Bad Body) result: {res.data.decode()}")
        assert res.status_code == 400

    print("\nAll dimension verification tests PASSED!")

if __name__ == "__main__":
    verify_dimensions()
