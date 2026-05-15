import json
from uuid import uuid4
from common_utils import return_response


class CreateCameraGroupRequest:
    """Request để tạo camera group (collection) mới"""
    def __init__(self, request):
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        self.group_name = r_dict.get("group_name")  # Tên collection (bắt buộc)
        self.cameras = r_dict.get("cameras", [])  # List of camera codes
        self.description = r_dict.get("description", "")  # Mô tả (optional)


class UpdateCameraGroupRequest:
    """Request để update camera group"""
    def __init__(self, request):
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        self.group_name = r_dict.get("group_name")
        self.cameras_to_add = r_dict.get("cameras_to_add", [])
        self.cameras_to_remove = r_dict.get("cameras_to_remove", [])


class AddCameraToGroupRequest:
    """Request để thêm camera vào group"""
    def __init__(self, request):
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        self.group_name = r_dict.get("group_name")
        self.cameras = r_dict.get("cameras", [])


class RemoveCameraFromGroupRequest:
    """Request để xóa camera khỏi group"""
    def __init__(self, request):
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        self.group_name = r_dict.get("group_name")
        self.cameras = r_dict.get("cameras", [])


class DeleteCameraGroupRequest:
    def __init__(self, request):
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        self.group_name = r_dict.get("group_name")


class ResetCameraGroupRequest:
    def __init__(self, request):
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        self.group_name = r_dict.get("group_name")


class RegisterUserRequest:
    def __init__(self, request):
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        self.id_ = r_dict.get("id")
        if not isinstance(self.id_, int):
            self.id_ = str(r_dict.get("id", str(uuid4()))).strip() or str(uuid4())
            
        # 1 face, multiple bodies (list)
        self.face_embedding = r_dict.get("face_embedding")
        self.body_embeddings = r_dict.get("body_embeddings", [])
        if not isinstance(self.body_embeddings, list):
            # fallback if single string provided
            if self.body_embeddings:
                self.body_embeddings = [self.body_embeddings]
            else:
                self.body_embeddings = []

        self.camera_code = r_dict.get("camera_code")
        self.extra_info = r_dict.get("extra_info", {})


class RegisterMultiUserRequest:
    def __init__(self, request):
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        self.id_ = r_dict.get("id")
        if not isinstance(self.id_, int):
            self.id_ = str(r_dict.get("id", str(uuid4()))).strip() or str(uuid4())
        self.embedding = r_dict.get("embedding")  # có thể là list hoặc str
        self.camera_code = r_dict.get("camera_code")
        self.extra_info = r_dict.get("extra_info", {})


class AddEmbeddingRequest:
    def __init__(self, request):
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        self.user_id = r_dict.get("user_id")
        self.embedding = r_dict.get("embedding")
        self.camera_code = r_dict.get("camera_code")


class UpdateEmbeddingRequest:
    def __init__(self, request):
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        self.user_id = r_dict.get("user_id")
        self.face_embedding = r_dict.get("face_embedding")
        self.body_embedding = r_dict.get("body_embedding")
        self.body_index = r_dict.get("body_index") 
        self.camera_code = r_dict.get("camera_code")


class UpdateUserExtraInfoRequest:
    def __init__(self, request):
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        self.user_id = r_dict.get("user_id")
        self.extra_info = r_dict.get("extra_info")
        self.camera_code = r_dict.get("camera_code")
        self.group_name = r_dict.get("group_name")



class QueryRequest:
    def __init__(self, request):
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        self.embedding = r_dict.get("embedding")
        self.camera_code = r_dict.get("camera_code")
        self.limit = int(r_dict.get("limit", 10))
        self.threshold = r_dict.get("threshold", 0.6)


class QueryAsyncRequest:
    def __init__(self, request):
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        self.embedding = r_dict.get("embedding")
        self.camera_code = r_dict.get("camera_code")
        self.limit = int(r_dict.get("limit", 10))
        self.threshold = r_dict.get("threshold", 0.0)
        self.callback_url = r_dict.get("callback_url", "")


class QueryMultiRequest:
    def __init__(self, request):
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        self.embedding = r_dict.get("embedding")
        self.camera_code = r_dict.get("camera_code")
        self.limit = int(r_dict.get("limit", 10))
        self.threshold = r_dict.get("threshold", 0.6)
        self.search_mode = r_dict.get("search_mode", "max")


class QueryMultiAsyncRequest:
    def __init__(self, request):
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        self.embedding = r_dict.get("embedding")
        self.camera_code = r_dict.get("camera_code")
        self.limit = int(r_dict.get("limit", 10))
        self.threshold = r_dict.get("threshold", 0.0)
        self.callback_url = r_dict.get("callback_url", "")
        self.search_mode = r_dict.get("search_mode", "max")


class ListIDsInGroupRequest:
    """Request để list các ID trong collection"""
    def __init__(self, request):
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        self.group_name = r_dict.get("group_name")
        self.limit = r_dict.get("limit", 100)
        self.offset = r_dict.get("offset", 0)


class GetIDInfoRequest:
    def __init__(self, request):
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        self.group_name = r_dict.get("group_name")
        self.user_ids = r_dict.get("user_ids", [])


class DeleteUserRequest:
    def __init__(self, request):
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        self.group_name = r_dict.get("group_name")
        self.camera_code = r_dict.get("camera_code")
        self.user_ids = r_dict.get("user_ids", [])


class LockUserRequest:
    def __init__(self, request):
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        self.user_ids = r_dict.get("user_ids", [])
        self.camera_code = r_dict.get("camera_code")
        self.group_name = r_dict.get("group_name")


class UnlockUserRequest:
    def __init__(self, request):
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        self.user_ids = r_dict.get("user_ids", [])
        self.camera_code = r_dict.get("camera_code")
        self.group_name = r_dict.get("group_name")


class InvalidArgumentException:
    def __init__(self, ex="Bad Request", message="REID-00010400", error_key="bad request"):
        self.error = ex
        self.message = message
        self.error_key = error_key

    def to_json(self):
        return return_response(self.__dict__)


class VisionAsyncRequest:
    def __init__(self, request):
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        self.id = r_dict.get("id", str(uuid4()))
        self.camera_code = r_dict.get("camera_code", "")
        self.bestshot = r_dict.get("bestshot", "")
        self.face_mask = r_dict.get("face_mask", "")
        self.prob_detect = r_dict.get("prob_detect", 0.0)
        self.embedding = r_dict.get("embedding")
        self.limit = int(r_dict.get("limit", 1))
        self.threshold = float(r_dict.get("threshold", 0.6))


class VisionItem:
    def __init__(self, camera_code, request):
        self.camera_code = camera_code
        self.request = request


class DualQueryRequest:
    def __init__(self, request):
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        self.face_embedding = r_dict.get("face_embedding")
        self.body_embedding = r_dict.get("body_embedding")
        self.camera_code = r_dict.get("camera_code")
        self.limit = int(r_dict.get("limit", 10))
        self.face_threshold = float(r_dict.get("face_threshold", 0.6))
        self.body_threshold = float(r_dict.get("body_threshold", 0.6))
