"""Flask web app with two tabs: an image classifier (CIFAR-10 CNN) and a house price predictor (Boston ANN).

Routes only live here. The ML work is in services/, settings are in config.py.
Run (development):  py -3.11 app.py   then open http://127.0.0.1:5000
"""
import logging

from flask import Flask, render_template, request

import config
from services import house_service, image_service
from services.model_loader import get_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("dl_app")

TABS = ("image", "house")


def load_models() -> None:
    """Load both models at startup: the app fails fast if a file is missing, and the first user isn't slow."""
    get_model(config.CIFAR_MODEL_PATH)
    get_model(config.BOSTON_MODEL_PATH)
    log.info("Both models loaded")


def render_page(tab: str = "image", status: int = 200, **context):
    """Render the single page with the chosen tab open. `context` holds results or error messages."""
    context.setdefault("form", {})
    html = render_template("index.html", tab=tab, features=config.HOUSE_FEATURES,
                           classes=config.CIFAR_CLASSES, **context)
    return html, status


def register_routes(app: Flask) -> None:
    @app.get("/")
    def index():
        tab = request.args.get("tab", "image")
        return render_page(tab if tab in TABS else "image")

    @app.post("/predict/image")
    def predict_image():
        upload = request.files.get("image")
        if upload is None or not upload.filename:
            return render_page("image", 400, image_error="Please choose an image file.")
        try:
            result = image_service.predict_image(upload.filename, upload.read())
        except image_service.InvalidImageError as err:
            return render_page("image", 400, image_error=str(err))
        top = result["predictions"][0]
        log.info("Image '%s' -> %s (%.0f%%)", upload.filename, top["label"], top["confidence"] * 100)
        return render_page("image", result=result)

    @app.post("/predict/house")
    def predict_house():
        try:
            price = house_service.predict_price(request.form)
        except house_service.InvalidHouseInputError as err:
            return render_page("house", 400, house_error=str(err), form=request.form)
        log.info("House price predicted: $%s", f"{price:,}")
        return render_page("house", price=price, form=request.form)

    @app.get("/health")
    def health():
        """Used by servers and monitoring tools to check the app is alive."""
        return {"status": "ok"}


def register_error_handlers(app: Flask) -> None:
    @app.errorhandler(413)
    def file_too_large(_error):
        return render_page("image", 413, image_error=f"File is too large (max {config.MAX_UPLOAD_MB} MB).")

    @app.errorhandler(500)
    def server_error(_error):
        log.exception("Unexpected error")
        return render_page("image", 500, page_error="Something went wrong on our side. Please try again.")


def create_app() -> Flask:
    """Build the app: settings -> models -> routes -> error pages."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_MB * 1024 * 1024
    load_models()
    register_routes(app)
    register_error_handlers(app)
    return app


app = create_app()

if __name__ == "__main__":
    # debug=False: debug mode shows code and a console to anyone who sees an error page - never use it live.
    app.run(host="127.0.0.1", port=5000, debug=False)
