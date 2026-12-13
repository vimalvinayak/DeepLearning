# Predictor: a Flask app serving two deep learning models

A small web app that serves two Keras models I trained:

| Tab | Model | What it does | Result on unseen test data |
|---|---|---|---|
| **Image classifier** | CNN trained on CIFAR-10 | upload a photo and get the top 3 of 10 classes (airplane, car, bird, cat, deer, dog, frog, horse, ship, truck) | 77% accuracy |
| **House price** | ANN trained on Boston Housing | enter 12 details about a house and get an estimated price | average error $2,850 (R² 0.78) |

Both models are trained in the notebooks in `../CIFAR-10` and `../Boston-House`.

## Run it

```bash
cd Flask_App
py -3.11 -m pip install -r requirements.txt
py -3.11 app.py
```
Open http://127.0.0.1:5000

## Test it

```bash
py -3.11 -m pytest
```
9 tests cover the pages, input validation (wrong file types, broken images, text in number fields, missing values) and a model sanity check.

## Project structure

```
Flask_App/
├── app.py                 # web routes only: pages, form posts, error pages, /health
├── config.py              # settings: model paths, upload rules, class names, form fields
├── services/
│   ├── model_loader.py    # loads each model once and reuses it
│   ├── image_service.py   # check upload -> preprocess like training -> predict top 3
│   └── house_service.py   # check 12 form values -> predict price
├── models/                # cifar10_cnn.keras, boston_price.keras
├── templates/index.html   # one page, two tabs
├── static/style.css
└── tests/test_app.py
```

## Design choices

- **Routes and ML logic are separate.** `app.py` handles the web side, and `services/` holds the model code, so each part can be tested and changed on its own.
- **Models load once at startup.** Loading takes seconds and predicting takes milliseconds. A missing model file stops the app at startup instead of failing on a user's request.
- **Preprocessing matches training exactly.** Images become 32×32 RGB scaled to 0-1. House scaling is a `Normalization` layer saved inside the model, so the app sends raw numbers.
- **Inputs are checked on the server.** File type, size limit (5 MB), readable image, and every house value must be a valid number of zero or more. Users get clear messages, not crashes.
- **Uploads are never saved to disk.** Images are processed in memory, and a small preview is shown on the page.
- **Production basics:** debug mode off, logging of each prediction, a `/health` endpoint for monitoring, and pinned library versions.

## Known limits

- CIFAR-10 photos are tiny (32×32), so similar classes like cat and dog get mixed up. A pickup truck is predicted as "automobile", because CIFAR's "truck" class only contains big lorries.
- The Boston data is from the 1970s, and prices were capped at $50,000, so the model never predicts much above that.
- Column `B` of the Boston dataset was removed because it is derived from race.

## Next steps

- Run behind a production server (for example `waitress` on Windows or `gunicorn` on Linux) and package with Docker.
- Deploy to the cloud (AWS) with CI/CD.
