import threading
import json
import uuid
import time

from dto.logger import logger
from global_variables import global_variables

class RedisCache:
    def __init__(self):
        pass

    @property
    def client(self):
        return global_variables.redis_client

    def get_session(self, session_id):
        if not self.client:
            return None
        data = self.client.get(session_id)
        if data:
            try:
                return json.loads(data)
            except:
                import pickle
                return pickle.loads(data)
        return None

    def set_session(self, session_id, result, timeout=15*60*60):
        if not self.client:
            return
        
        # Serialize with JSON, fallback to pickle
        try:
            serialized_data = json.dumps(result)
        except TypeError:
            import pickle
            serialized_data = pickle.dumps(result)
            
        self.client.setex(session_id, timeout, serialized_data)

    def delete_session(self, session_id):
        if not self.client:
            return
        self.client.delete(session_id)

    # def lock_users(self, user_ids, camera_code=None, timeout=15*60*60):
    #     """Lock users by setting entries in Redis. Supports camera-specific locking."""
    #     if not self.client:
    #         return
    #     prefix = f"user_lock:{camera_code}" if camera_code else "user_lock"
    #     for uid in user_ids:
    #         self.client.setex(f"{prefix}:{uid}", timeout, 1)

    # def unlock_users(self, user_ids, camera_code=None):
    #     """Unlock users by deleting entries from Redis. Supports camera-specific unlocking."""
    def is_user_locked(self, user_id, group_name=None):
        """Check if a user is locked globally or for a specific group."""
        if not self.client:
            return False
        
        # Check global lock
        global_key = f"user_lock:{user_id}"
        if self.client.exists(global_key) == 1:
            logger.info(f"User {user_id} is globally locked (key: {global_key})")
            return True
            
        # Check group-specific lock
        if group_name:
            group_key = f"user_lock:group:{group_name}:{user_id}"
            if self.client.exists(group_key) == 1:
                logger.info(f"User {user_id} is locked for group {group_name} (key: {group_key})")
                return True
                
        return False

    def get_locked_users(self):
        """Get all locked user IDs and their scopes (global or group)."""
        if not self.client:
            return []
        
        results = []
        # Get all keys starting with user_lock:
        keys = self.client.keys("user_lock:*")
        for k in keys:
            key_str = k.decode("utf-8")
            parts = key_str.split(":")
            
            if key_str.startswith("user_lock:group:"):
                # Format: user_lock:group:GROUP_NAME:USER_ID
                if len(parts) >= 4:
                    results.append({
                        "user_id": parts[3],
                        "scope": "group",
                        "group_name": parts[2]
                    })
            else:
                # Format: user_lock:USER_ID
                if len(parts) >= 2:
                    results.append({
                        "user_id": parts[1],
                        "scope": "global",
                        "group_name": None
                    })
        return results

    def lock_users(self, user_ids, group_name=None, timeout=15*60*60):
        """Lock users by setting entries in Redis. Supports group-specific locking."""
        if not self.client:
            return
        prefix = f"user_lock:group:{group_name}" if group_name else "user_lock"
        for uid in user_ids:
            self.client.setex(f"{prefix}:{uid}", timeout, 1)

    def unlock_users(self, user_ids, group_name=None):
        """Unlock users by removing entries from Redis."""
        if not self.client:
            return
        prefix = f"user_lock:group:{group_name}" if group_name else "user_lock"
        for uid in user_ids:
            self.client.delete(f"{prefix}:{uid}")

cache = RedisCache()

camera_locks = {}
camera_locks_mutex = threading.Lock()

class CacheLock:
    def __init__(self, camera_code):
        self.camera_code = camera_code
        self.client = global_variables.redis_client
        self.lock_name = f"lock:camera:{camera_code}"
        self.token = str(uuid.uuid4())
        self.acquired = False
        self.local_lock = None

    def __enter__(self):
        if self.client:
            # Distributed Redis Lock
            timeout = 30
            start_time = time.time()
            while time.time() - start_time < timeout:
                if self.client.set(self.lock_name, self.token, nx=True, ex=60):
                    self.acquired = True
                    return self
                time.sleep(0.05)
            raise TimeoutError(f"Could not acquire lock for {self.camera_code}")
        else:
            # Fallback local lock
            with camera_locks_mutex:
                if self.camera_code not in camera_locks:
                    camera_locks[self.camera_code] = threading.Lock()
                self.local_lock = camera_locks[self.camera_code]
            self.local_lock.acquire()
            self.acquired = True
            return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.acquired:
            if self.client:
                # Safe release with Lua script
                script = """
                if redis.call("get", KEYS[1]) == ARGV[1] then
                    return redis.call("del", KEYS[1])
                else
                    return 0
                end
                """
                self.client.eval(script, 1, self.lock_name, self.token)
            else:
                if self.local_lock:
                    self.local_lock.release()

def get_camera_lock(camera_code):
    return CacheLock(camera_code)
