import json
from uuid import uuid4
from common_utils import return_response


class CreateCameraGroupRequest:
    """Request để tạo camera group (collection) mới"""
    def __init__(self, request):
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        self.collection_name = r_dict.get("collection_name")  # Tên collection (bắt buộc)
        self.cameras = r_dict.get("cameras", [])  # List of camera codes
        self.description = r_dict.get("description", "")  # Mô tả (optional)


class UpdateCameraGroupRequest:
    """Request để update camera group"""
    def __init__(self, request):
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        self.collection_name = r_dict.get("collection_name")
        self.cameras_to_add = r_dict.get("cameras_to_add", [])
        self.cameras_to_remove = r_dict.get("cameras_to_remove", [])


class AddCameraToGroupRequest:
    """Request để thêm camera vào group"""
    def __init__(self, request):
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        self.collection_name = r_dict.get("collection_name")
        self.cameras = r_dict.get("cameras", [])


class RemoveCameraFromGroupRequest:
    """Request để xóa camera khỏi group"""
    def __init__(self, request):
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        self.collection_name = r_dict.get("collection_name")
        self.cameras = r_dict.get("cameras", [])


class DeleteCameraGroupRequest:
    def __init__(self, request):
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        self.collection_name = r_dict.get("collection_name")


class RegisterUserRequest:
    def __init__(self, request):
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        self.id_ = r_dict.get("id")
        if not isinstance(self.id_, int):
            self.id_ = str(r_dict.get("id", str(uuid4()))).strip() or str(uuid4())
        self.embedding = r_dict.get("embedding")
        self.camera_code = r_dict.get("camera_code")
        self.extra_info = r_dict.get("extra_info", {})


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


class ListIDsInGroupRequest:
    """Request để list các ID trong collection"""
    def __init__(self, request):
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        self.collection_name = r_dict.get("collection_name")
        self.limit = r_dict.get("limit", 100)
        self.offset = r_dict.get("offset", 0)


class GetIDInfoRequest:
    def __init__(self, request):
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        self.collection_name = r_dict.get("collection_name")
        self.user_ids = r_dict.get("user_ids", [])


class DeleteUserRequest:
    def __init__(self, request):
        content = request.data
        r_dict = json.loads(content.decode("utf-8"))
        self.collection_name = r_dict.get("collection_name")
        self.camera_code = r_dict.get("camera_code")
        self.user_ids = r_dict.get("user_ids", [])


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
