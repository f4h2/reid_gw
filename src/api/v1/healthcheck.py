"""
Healthcheck API
"""
import flask
from flask import request

from common_utils import return_response
from global_variables import global_variables
from obj.qdrant import get_collections

app = flask.Blueprint("healthcheck", __name__)


@app.route("/health", methods=["GET"])
def health_check():
    """
    Basic health check
    """
    return return_response({
        "message": "REID-00000000",
        "object": {
            "status": "healthy",
            "version": global_variables.APP_VERSION,
            "msg": "success"
        }
    })


@app.route("/ready", methods=["GET"])
def ready_check():
    """
    Readiness check - checks Qdrant and PostgreSQL connection
    """
    try:
        # Check Qdrant connection
        collections = get_collections(global_variables.qdrant_client)
        qdrant_ready = True
    except:
        qdrant_ready = False
    
    # Check PostgreSQL connection
    postgres_ready = global_variables.db.is_connected()
    
    is_ready = qdrant_ready and postgres_ready
    
    if is_ready:
        return return_response({
            "message": "REID-00000000",
            "object": {
                "status": "ready",
                "qdrant": "connected",
                "postgres": "connected",
                "msg": "success"
            }
        })
    else:
        return return_response({
            "message": "REID-00000500",
            "error_key": "not_ready",
            "error": "Service not ready",
            "object": {
                "status": "not_ready",
                "qdrant": "connected" if qdrant_ready else "disconnected",
                "postgres": "connected" if postgres_ready else "disconnected"
            }
        })


@app.route("/", methods=["GET"])
def root():
    """
    Root endpoint
    """
    return return_response({
        "message": "REID-00000000",
        "object": {
            "service": "Reid-Qdrant Gateway",
            "version": global_variables.APP_VERSION,
            "status": "running",
            "msg": "success"
        }
    })
