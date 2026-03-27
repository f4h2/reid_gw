import threading
import json
import uuid
import time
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
