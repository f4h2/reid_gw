SETTINGS = [
    # Qdrant connection
    ("--vector_db-host", "vector_db_host", "localhost", "Qdrant host"),
    ("--vector_db-port", "vector_db_port", "6333", "Qdrant port"),
    ("--protocol", "protocol", "https", "grpc || https"),
    
    # Vector configuration
    ("--face-dimension", "face_dimension", "512", "face embedding dimension"),
    ("--body-dimension", "body_dimension", "1024", "body embedding dimension"),
    ("--distance-metric", "distance_metric", "COSINE", "COSINE || DOT || EUCLID"),
    ("--hnsw-config", "hnsw_config", "32,512,512", "format: M,efConstruction,efSearch"),
    
    # Service configuration
    ("--service-port", "service_port", "7804", "service port"),
    ("--project-name", "project_name", "reid-gw", "project name"),
    
    # PostgreSQL configuration
    ("--pg-host", "pg_host", "localhost", "PostgreSQL host"),
    ("--pg-port", "pg_port", "5432", "PostgreSQL port"),
    ("--pg-user", "pg_user", "postgres", "PostgreSQL user"),
    ("--pg-password", "pg_password", "postgres", "PostgreSQL password"),
    ("--pg-database", "pg_database", "reid_cache", "PostgreSQL database"),
    
    # Redis configuration
    ("--redis-host", "redis_host", "localhost", "Redis host"),
    ("--redis-port", "redis_port", "6379", "Redis port"),
    ("--redis-db", "redis_db", "0", "Redis database index"),
    
    # Queue configuration
    ("--max-size-queue", "max_size_queue", "300", "max queue size for async queries"),
    ("--num-workers", "num_workers", "3", "number of worker processes"),
    ("--num-threads-per-worker", "num_threads_per_worker", "4", "threads per worker"),
    
    # Collection naming
    ("--camera-group-prefix", "camera_group_prefix", "REID_GROUP_", "prefix for camera group collections"),
    ("--metadata-collection", "metadata_collection", "REID_METADATA", "collection to store metadata"),
    ("--similarity-rate", "similarity_rate", "0.8,0.2", "rate for cosine and euclidean similarity: cosine_rate,euclidean_rate"),
]
