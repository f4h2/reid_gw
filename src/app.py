import json
import logging

import flask
from flask import request, Response
from flask_cors import CORS

from api.v1.camera_groups import app as camera_groups_api
from api.v1.users import app as users_api
from api.v1.query import app as query_api
from api.v1.dual_search import app as dual_search_api
from api.v1.healthcheck import app as healthcheck_api
from global_variables import global_variables
from common_utils import return_response

from worker import start_workers
from vision_worker import start_vision_workers


class IgnoreHealthCheck(logging.Filter):
    def filter(self, record):
        return "/health" not in record.getMessage() and "/ready" not in record.getMessage()


werkzeug_logger = logging.getLogger("werkzeug")
werkzeug_logger.addFilter(IgnoreHealthCheck())

app = flask.Flask(__name__)
CORS(app)

# Register blueprints
app.register_blueprint(camera_groups_api, url_prefix="/groups/")
app.register_blueprint(users_api, url_prefix="/users/")
app.register_blueprint(query_api, url_prefix="/query/")
app.register_blueprint(dual_search_api, url_prefix="/query/dual/")
app.register_blueprint(healthcheck_api, url_prefix="/")


def error_request(error_key, error="Internal Server Error"):
    response_result = {
        "error": error,
        "message": "REID-00000500",
        "error_key": error_key
    }
    return return_response(response_result)


def after_request(response: Response):
    if response.status_code == 500:
        try:
            res = response.get_json()
            if res and "error" in res:
                return response
        except:
            pass
    return response


class RUN:
    def run(self):
        self.init_app(app)

    @staticmethod
    def init_app(app):
        # Setup request hooks
        before_request_funcs = app.before_request_funcs.get(None, [])
        app.before_request_funcs = {None: before_request_funcs}
        
        after_request_funcs = app.after_request_funcs.get(None, [])
        after_request_funcs.append(after_request)
        app.after_request_funcs = {None: after_request_funcs}
        
        # Run the app
        print(f"\n{'='*60}")
        print(f"  Reid-Qdrant Gateway v{global_variables.APP_VERSION}")
        print(f"  Port: {global_variables.service_port}")
        print(f"  Qdrant: {global_variables.vector_db_host}:{global_variables.vector_db_port}")
        print(f"  Face Dimension: {global_variables.face_dimension}")
        print(f"  Body Dimension: {global_variables.body_dimension}")
        print(f"  Distance Metric: {global_variables.distance_metric}")
        print(f"{'='*60}\n")
        
        start_workers()
        
        app.run(
            threaded=True,
            host="0.0.0.0",
            port=global_variables.service_port
        )
