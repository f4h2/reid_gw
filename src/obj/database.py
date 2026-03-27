from sqlalchemy import create_engine, Column, String, Text, BigInteger, DateTime, ForeignKey, Index, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import sessionmaker, relationship, declarative_base
from sqlalchemy.sql import func
from datetime import datetime, timedelta
import json
import time
from dto.logger import logger

Base = declarative_base()


class Collection(Base):
    __tablename__ = 'collections'
    
    id = Column(BigInteger, primary_key=True, autoincrement=True)
    collection_name = Column(String(255), unique=True, nullable=False)
    description = Column(Text, nullable=True)
    created_at = Column(DateTime, default=func.current_timestamp())
    updated_at = Column(DateTime, default=func.current_timestamp(), onupdate=func.current_timestamp())
    
    # Relationships
    cameras = relationship("Camera", back_populates="collection", cascade="all, delete-orphan")
    user_counter = relationship("UserCounter", back_populates="collection", uselist=False, cascade="all, delete-orphan")
    users = relationship("User", back_populates="collection", cascade="all, delete-orphan")


class User(Base):
    __tablename__ = 'users'
    
    id = Column(String(255), primary_key=True)
    user_id = Column(BigInteger, nullable=False)
    collection_id = Column(BigInteger, ForeignKey('collections.id', ondelete='CASCADE'), nullable=False)
    camera_code = Column(String(255), nullable=True)
    extra_info = Column(JSONB, nullable=True)
    created_at = Column(DateTime, default=func.current_timestamp())
    
    # Relationships
    collection = relationship("Collection", back_populates="users")
    
    __table_args__ = (
        Index('idx_users_collection', 'collection_id'),
    )


class Camera(Base):
    __tablename__ = 'cameras'
    
    id = Column(BigInteger, primary_key=True, autoincrement=True)
    camera_code = Column(String(255), unique=True, nullable=False)
    collection_id = Column(BigInteger, ForeignKey('collections.id', ondelete='CASCADE'), nullable=False)
    created_at = Column(DateTime, default=func.current_timestamp())
    
    # Relationships
    collection = relationship("Collection", back_populates="cameras")
    
    __table_args__ = (
        Index('idx_cameras_collection', 'collection_id'),
    )


class UserCounter(Base):
    __tablename__ = 'user_counters'
    
    id = Column(BigInteger, primary_key=True, autoincrement=True)
    collection_id = Column(BigInteger, ForeignKey('collections.id', ondelete='CASCADE'), unique=True, nullable=False)
    last_user_id = Column(BigInteger, default=0)
    
    # Relationships
    collection = relationship("Collection", back_populates="user_counter")


class AsyncTask(Base):
    __tablename__ = 'async_tasks'
    
    task_id = Column(String(64), primary_key=True)
    task_data = Column(JSONB, nullable=False)
    status = Column(String(32), default='queued')
    created_at = Column(DateTime, default=func.current_timestamp())
    expire_at = Column(DateTime, default=lambda: datetime.utcnow() + timedelta(hours=1))
    
    __table_args__ = (
        Index('idx_async_tasks_expire', 'expire_at'),
    )


class PostgresDatabase:

    def __init__(self, pg_host="localhost", pg_port="5432", pg_user="postgres", 
                 pg_password="postgres", pg_database="reid_db"):
        self.engine = None
        self.Session = None
        
        database_url = f"postgresql://{pg_user}:{pg_password}@{pg_host}:{pg_port}/{pg_database}"
        
        # Retry connection and table creation
        max_retries = 10
        retry_interval = 3
        
        for i in range(max_retries):
            try:
                self.engine = create_engine(
                    database_url, 
                    pool_pre_ping=True, 
                    pool_size=10, 
                    max_overflow=20,
                    connect_args={'connect_timeout': 5}
                )
                self.Session = sessionmaker(bind=self.engine)
                
                # Test connection and initialize tables
                if self.is_connected():
                    self._init_tables()
                    logger.info(f"Connected to PostgreSQL at {pg_host}:{pg_port}/{pg_database}")
                    return # Success
                else:
                    raise Exception("Could not establish connection to PostgreSQL")
                    
            except Exception as e:
                logger.warning(f"Connection attempt {i+1}/{max_retries} failed: {str(e)}")
                if i < max_retries - 1:
                    time.sleep(retry_interval)
                else:
                    logger.error(f"Failed to connect to PostgreSQL after {max_retries} attempts.")
                    self.engine = None
                    self.Session = None
    
    def _init_tables(self):
        if self.engine is None:
            return
        try:
            # Check if connection is alive before creating tables
            with self.engine.connect() as conn:
                Base.metadata.create_all(self.engine)
                logger.info("Database tables verified/initialized")
        except Exception as e:
            logger.error(f"Error initializing tables: {str(e)}")
            raise e # Raise to trigger retry in __init__
    
    def _get_session(self):
        if self.Session is None:
            return None
        return self.Session()
    
    def is_connected(self):
        if self.engine is None:
            return False
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except:
            return False

    # ==================== Collection Methods ====================

    def create_collection(self, collection_name, description, cameras):
        session = self._get_session()
        if session is None:
            return None
        try:
            # Create collection
            collection = Collection(
                collection_name=collection_name,
                description=description
            )
            session.add(collection)
            session.flush()
            
            # Create cameras
            for camera_code in cameras:
                camera = Camera(camera_code=camera_code, collection_id=collection.id)
                session.add(camera)
            
            # Create user counter
            counter = UserCounter(collection_id=collection.id, last_user_id=0)
            session.add(counter)
            
            session.commit()
            return collection_name
        except Exception as e:
            session.rollback()
            logger.error(f"Error creating collection: {str(e)}")
            return None
        finally:
            session.close()
    
    def get_collection(self, collection_name):
        session = self._get_session()
        if session is None:
            return None
        try:
            collection = session.query(Collection).filter_by(collection_name=collection_name).first()
            if not collection:
                return None
            
            return {
                'collection_name': collection.collection_name,
                'description': collection.description,
                'created_at': collection.created_at.isoformat() if collection.created_at else None,
                'updated_at': collection.updated_at.isoformat() if collection.updated_at else None,
                'cameras': [c.camera_code for c in collection.cameras]
            }
        except Exception as e:
            logger.error(f"Error getting collection {collection_name}: {str(e)}")
            return None
        finally:
            session.close()
    
    def collection_exists(self, collection_name):
        session = self._get_session()
        if session is None:
            return False
        try:
            exists = session.query(Collection).filter_by(collection_name=collection_name).first() is not None
            return exists
        except Exception as e:
            logger.error(f"Error checking collection {collection_name}: {str(e)}")
            return False
        finally:
            session.close()
    
    def get_all_collections(self):
        session = self._get_session()
        if session is None:
            return []
        try:
            collections = session.query(Collection).order_by(Collection.collection_name).all()
            result = []
            for col in collections:
                result.append({
                    "id":col.id,
                    'collection_name': col.collection_name,
                    'description': col.description,
                    'created_at': col.created_at.isoformat() if col.created_at else None,
                    'updated_at': col.updated_at.isoformat() if col.updated_at else None,
                    'cameras': [c.camera_code for c in col.cameras]
                })
            return result
        except Exception as e:
            logger.error(f"Error getting all collections: {str(e)}")
            return []
        finally:
            session.close()
    
    def update_collection(self, collection_name, description=None):
        session = self._get_session()
        if session is None:
            return False
        try:
            if description is None:
                return True
            
            collection = session.query(Collection).filter_by(collection_name=collection_name).first()
            if collection:
                collection.description = description
                collection.updated_at = func.current_timestamp()
                session.commit()
            return True
        except Exception as e:
            session.rollback()
            logger.error(f"Error updating collection {collection_name}: {str(e)}")
            return False
        finally:
            session.close()
    
    def delete_collection(self, collection_name):
        session = self._get_session()
        if session is None:
            return False
        try:
            collection = session.query(Collection).filter_by(collection_name=collection_name).first()
            if collection:
                session.delete(collection)
                session.commit()
            return True
        except Exception as e:
            session.rollback()
            logger.error(f"Error deleting collection {collection_name}: {str(e)}")
            return False
        finally:
            session.close()
    

    def get_collection_by_camera(self, camera_code):
        session = self._get_session()
        if session is None:
            return None
        try:
            camera = session.query(Camera).filter_by(camera_code=camera_code).first()
            if camera and camera.collection:
                return camera.collection.collection_name
            return None
        except Exception as e:
            logger.error(f"Error getting collection for camera {camera_code}: {str(e)}")
            return None
        finally:
            session.close()
    
    def camera_exists(self, camera_code):
        return self.get_collection_by_camera(camera_code) is not None
    
    def add_camera_to_collection(self, camera_code, collection_name):
        session = self._get_session()
        if session is None:
            return False
        try:
            collection = session.query(Collection).filter_by(collection_name=collection_name).first()
            if not collection:
                return False
                
            camera = Camera(camera_code=camera_code, collection_id=collection.id)
            session.add(camera)
            
            collection.updated_at = func.current_timestamp()
            
            session.commit()
            return True
        except Exception as e:
            session.rollback()
            logger.error(f"Error adding camera {camera_code} to collection {collection_name}: {str(e)}")
            return False
        finally:
            session.close()
    
    def remove_camera_from_collection(self, camera_code, collection_name):
        session = self._get_session()
        if session is None:
            return False
        try:
            collection = session.query(Collection).filter_by(collection_name=collection_name).first()
            if not collection:
                return False
                
            camera = session.query(Camera).filter_by(
                camera_code=camera_code, 
                collection_id=collection.id
            ).first()
            if camera:
                session.delete(camera)
            
            # Update collection timestamp
            collection.updated_at = func.current_timestamp()
            
            session.commit()
            return True
        except Exception as e:
            session.rollback()
            logger.error(f"Error removing camera {camera_code} from collection {collection_name}: {str(e)}")
            return False
        finally:
            session.close()
    
    def get_cameras_in_collection(self, collection_name):
        session = self._get_session()
        if session is None:
            return []
        try:
            collection = session.query(Collection).filter_by(collection_name=collection_name).first()
            if not collection:
                return []
            return [c.camera_code for c in collection.cameras]
        except Exception as e:
            logger.error(f"Error getting cameras for collection {collection_name}: {str(e)}")
            return []
        finally:
            session.close()
    

    def get_next_user_id(self, collection_name):
        session = self._get_session()
        if session is None:
            return None
        try:
            collection = session.query(Collection).filter_by(collection_name=collection_name).first()
            if not collection:
                return None
            counter = session.query(UserCounter).filter_by(collection_id=collection.id).with_for_update().first()
            if counter:
                counter.last_user_id += 1
                next_id = counter.last_user_id
                session.commit()
                return next_id
            return None
        except Exception as e:
            session.rollback()
            logger.error(f"Error getting next user ID for collection {collection_name}: {str(e)}")
            return None
        finally:
            session.close()
            
    # ==================== User Data Methods ====================
    
    def add_user(self, id_, user_id, collection_name, camera_code=None, extra_info=None):
        session = self._get_session()
        if session is None:
            return False
        try:
            collection = session.query(Collection).filter_by(collection_name=collection_name).first()
            if not collection:
                return False
                
            user = User(
                id=str(id_),
                user_id=user_id,
                collection_id=collection.id,
                camera_code=camera_code,
                extra_info=extra_info
            )
            session.add(user)
            session.commit()
            return True
        finally:
            session.close()

    def delete_users(self, collection_name, user_ids):
        session = self._get_session()
        if session is None:
            return False
        try:
            collection = session.query(Collection).filter_by(collection_name=collection_name).first()
            if not collection:
                return False
            
            # Delete users by user_id within the specific collection
            session.query(User).filter(
                User.collection_id == collection.id,
                User.user_id.in_(user_ids)
            ).delete(synchronize_session=False)
            
            session.commit()
            return True
        except Exception as e:
            session.rollback()
            logger.error(f"Error deleting users from postgres: {str(e)}")
            return False
        finally:
            session.close()
            
    def get_users_by_collection(self, collection_name, limit=None, offset=0):
        session = self._get_session()
        if session is None:
            return []
        try:
            collection = session.query(Collection).filter_by(collection_name=collection_name).first()
            if not collection:
                return []
            
            query = session.query(User).filter_by(collection_id=collection.id)
            if offset > 0:
                query = query.offset(offset)
            if limit is not None:
                query = query.limit(limit)
                
            users = query.all()
            
            result = []
            for u in users:
                result.append({
                    "id": u.id,
                    "user_id": u.user_id,
                    "camera_code": u.camera_code,
                    "extra_info": u.extra_info,
                    "created_at": u.created_at.isoformat() if u.created_at else None
                })
            return result
        except Exception as e:
            logger.error(f"Error getting users for collection {collection_name}: {str(e)}")
            return []
        finally:
            session.close()

    def count_users_by_collection(self, collection_name):
        session = self._get_session()
        if session is None:
            return 0
        try:
            collection = session.query(Collection).filter_by(collection_name=collection_name).first()
            if not collection:
                return 0
            count = session.query(User).filter_by(collection_id=collection.id).count()
            return count
        except Exception as e:
            logger.error(f"Error counting users for collection {collection_name}: {str(e)}")
            return 0
        finally:
            session.close()
    
    # ==================== Async Task Methods ====================
    
    def create_task(self, task_id, task_data, expire_seconds=3600):
        session = self._get_session()
        if session is None:
            return False
        try:
            task = AsyncTask(
                task_id=task_id,
                task_data=task_data,
                status=task_data.get('status', 'queued'),
                expire_at=datetime.utcnow() + timedelta(seconds=expire_seconds)
            )
            session.add(task)
            session.commit()
            return True
        except Exception as e:
            session.rollback()
            logger.error(f"Error creating task {task_id}: {str(e)}")
            return False
        finally:
            session.close()
    
    def get_task(self, task_id):
        session = self._get_session()
        if session is None:
            return None
        try:
            task = session.query(AsyncTask).filter(
                AsyncTask.task_id == task_id,
                AsyncTask.expire_at > datetime.utcnow()
            ).first()
            if task:
                data = task.task_data
                if isinstance(data, str):
                    data = json.loads(data)
                data['status'] = task.status
                return data
            return None
        except Exception as e:
            logger.error(f"Error getting task {task_id}: {str(e)}")
            return None
        finally:
            session.close()
    
    def update_task(self, task_id, task_data):
        """Update task data and status"""
        session = self._get_session()
        if session is None:
            return False
        try:
            task = session.query(AsyncTask).filter_by(task_id=task_id).first()
            if task:
                task.task_data = task_data
                task.status = task_data.get('status', 'queued')
                session.commit()
            return True
        except Exception as e:
            session.rollback()
            logger.error(f"Error updating task {task_id}: {str(e)}")
            return False
        finally:
            session.close()
    
    def cleanup_expired_tasks(self):
        """Remove expired tasks"""
        session = self._get_session()
        if session is None:
            return 0
        try:
            deleted = session.query(AsyncTask).filter(
                AsyncTask.expire_at < datetime.utcnow()
            ).delete()
            session.commit()
            return deleted
        except Exception as e:
            session.rollback()
            logger.error(f"Error cleaning up tasks: {str(e)}")
            return 0
        finally:
            session.close()
