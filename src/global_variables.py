from config import get_argument
from obj.qdrant import create_connection
from obj.database import PostgresDatabase
from multiprocessing import Queue, Value, Lock
import ctypes
import redis

queue_counter = Value(ctypes.c_int, 0)
queue_counter_lock = Lock()


class GlobalVariable:
    APP_VERSION = "1.0.0"

    def __init__(self):
        self.args = get_argument()
        
        # Qdrant configuration
        self.vector_db_host = self.args.get("vector_db_host")
        self.vector_db_port = int(self.args.get("vector_db_port"))
        self.protocol = self.args.get("protocol")
        self.face_dimension = int(self.args.get("face_dimension", 512))
        self.body_dimension = int(self.args.get("body_dimension", 1024))
        self.distance_metric = self.args.get("distance_metric")
        
        # HNSW configuration
        self.hnsw_config = list(map(int, self.args.get("hnsw_config").split(",")))
        self.default_param_hnsw_construct = {
            "m": self.hnsw_config[0],
            "ef_construct": self.hnsw_config[1],
            "on_disk": False,
            "hnsw_ef": self.hnsw_config[2]
        }
        
        # Initialize Qdrant client
        self.qdrant_client = None
        self.init_vector_db_conn()
        
        # Service configuration
        self.service_port = int(self.args.get("service_port"))
        self.project_name = self.args.get("project_name")
        self.similarity_rate = self.args.get("similarity_rate", "0.8,0.2")
        
        self.max_size_queue = int(self.args.get("max_size_queue", 300))
        self.query_queue = Queue(maxsize=self.max_size_queue)
        self.vision_queue = Queue(maxsize=self.max_size_queue)
        self.queue_counter = queue_counter
        self.queue_counter_lock = queue_counter_lock
        
        # PostgreSQL database
        self.db = PostgresDatabase(
            pg_host=self.args.get("pg_host"),
            pg_port=self.args.get("pg_port"),
            pg_user=self.args.get("pg_user"),
            pg_password=self.args.get("pg_password"),
            pg_database=self.args.get("pg_database")
        )
        
        # Redis database
        try:
            self.redis_client = redis.Redis(
                host=self.args.get("redis_host"),
                port=int(self.args.get("redis_port")),
                db=int(self.args.get("redis_db")),
                decode_responses=False # Keep it false to support bytes/pickle
            )
            # Test connection
            self.redis_client.ping()
        except Exception as e:
            print(f"Error connecting to Redis: {e}")
            self.redis_client = None
        
        self.num_workers = int(self.args.get("num_workers"))
        self.num_threads_per_worker = int(self.args.get("num_threads_per_worker"))

    def init_vector_db_conn(self):
        self.qdrant_client = create_connection(
            self.vector_db_host,
            self.vector_db_port,
            self.protocol
        )

    def get_next_user_id(self, group_name):
        next_id = self.db.get_next_user_id(group_name)
        if next_id is None:
            return 1
        return next_id


global_variables = GlobalVariable()
