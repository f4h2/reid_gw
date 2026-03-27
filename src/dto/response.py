class BaseResponse:
    def __init__(self, results, message="REID-00000000", next_page=None, prev_page=None):
        self.message = message
        self.next_page = next_page
        self.prev_page = prev_page
        self.results = results

    def as_dict(self):
        return self.__dict__


class CameraGroupResponse:
    """Response cho camera group operations"""
    def __init__(self, group_id, cameras=None, message="REID-00000000"):
        self.message = message
        self.group_id = group_id
        self.cameras = cameras or []

    def as_dict(self):
        return self.__dict__


class RegisterUserResponse:
    """Response cho register user"""
    def __init__(self, user_id, group_id, message="REID-00000000"):
        self.message = message
        self.user_id = user_id
        self.group_id = group_id

    def as_dict(self):
        return self.__dict__


class QueryResultItem:
    """Single query result item"""
    def __init__(self, user_id, id_track, prob, extra_info=None):
        self.user_id = user_id
        self.id_track = id_track
        self.prob = prob
        self.extra_info = extra_info or {}

    def as_dict(self):
        return self.__dict__


class QueryResponse:
    """Response cho query"""
    def __init__(self, results, id_track, message="REID-00000000"):
        self.message = message
        self.id_track = id_track
        self.results = results  # List of QueryResultItem

    def as_dict(self):
        return {
            "message": self.message,
            "id_track": self.id_track,
            "results": [r.as_dict() if hasattr(r, 'as_dict') else r for r in self.results]
        }


class AsyncQueryResponse:
    """Response cho async query"""
    def __init__(self, task_id, status="queued", message="REID-00000000"):
        self.message = message
        self.task_id = task_id
        self.status = status

    def as_dict(self):
        return self.__dict__


class ListGroupsResponse:
    """Response cho list camera groups"""
    def __init__(self, groups, total, message="REID-00000000"):
        self.message = message
        self.groups = groups
        self.total = total

    def as_dict(self):
        return self.__dict__


class ListIDsResponse:
    """Response cho list IDs trong group"""
    def __init__(self, user_ids, total, group_id, message="REID-00000000"):
        self.message = message
        self.group_id = group_id
        self.user_ids = user_ids
        self.total = total

    def as_dict(self):
        return self.__dict__


class UserInfoResponse:
    """Response cho get user info"""
    def __init__(self, users, group_id, message="REID-00000000"):
        self.message = message
        self.group_id = group_id
        self.users = users

    def as_dict(self):
        return self.__dict__
