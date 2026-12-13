def test_health(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/readyz").status_code == 200


def test_predict_text(client):
    r = client.post("/api/v1/predict/text", json={"text": "This is awesome, I love it"})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "positive"
    assert body["modalities"] == ["text"]
    assert body["per_modality"][0]["modality"] == "text"


def test_predict_text_validation(client):
    assert client.post("/api/v1/predict/text", json={"text": ""}).status_code == 422


def test_predict_multimodal(client, png_bytes, wav_bytes):
    r = client.post(
        "/api/v1/predict/multimodal",
        data={"text": "so sad"},
        files={"image": ("face.png", png_bytes, "image/png"), "audio": ("clip.wav", wav_bytes, "audio/wav")},
    )
    assert r.status_code == 200
    assert set(r.json()["modalities"]) == {"text", "image", "audio"}


def test_multimodal_requires_input(client):
    assert client.post("/api/v1/predict/multimodal", data={}).status_code == 422


def test_multimodal_rejects_bad_type(client):
    r = client.post("/api/v1/predict/multimodal", files={"image": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_history_crud_and_stats(client):
    for t in ("I love it", "I hate it", "great"):
        client.post("/api/v1/predict/text", json={"text": t})

    items = client.get("/api/v1/predictions").json()
    assert len(items) == 3
    assert len(client.get("/api/v1/predictions", params={"label": "positive"}).json()) == 2

    stats = client.get("/api/v1/predictions/stats").json()
    assert stats["total"] == 3 and stats["by_label"]["negative"] == 1

    pid = items[0]["id"]
    assert client.get(f"/api/v1/predictions/{pid}").status_code == 200
    assert client.delete(f"/api/v1/predictions/{pid}").status_code == 204
    assert client.get(f"/api/v1/predictions/{pid}").status_code == 404
