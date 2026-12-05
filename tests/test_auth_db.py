import auth
import db


def test_register_and_login_roles():
    u, err = auth.register("Test Patient", "p1@x.com", "motdepasse1")
    assert err is None and u["role"] == "patient"
    assert auth.authenticate("p1@x.com", "motdepasse1")[0]["id"] == u["id"]
    assert auth.authenticate("p1@x.com", "mauvais")[0] is None


def test_password_and_email_rules():
    assert auth.register("A", "a@x.com", "motdepasse1")[1]  # nom trop court
    assert auth.register("Alice", "pas-un-mail", "motdepasse1")[1]
    assert auth.register("Alice", "al@x.com", "court1")[1]
    assert auth.register("Alice", "al@x.com", "uniquementlettres")[1]


def test_doctor_requires_code():
    assert auth.register("Dr Z", "dz@x.com", "motdepasse1", "medecin", "faux")[1]
    u, err = auth.register("Dr Z", "dz@x.com", "motdepasse1", "medecin", auth.doctor_code(), "Cardiologie")
    assert err is None and u["role"] == "medecin" and u["specialite"] == "Cardiologie"


def test_lockout_after_5_failures():
    auth.register("Lock Me", "lock@x.com", "motdepasse1")
    for _ in range(5):
        auth.authenticate("lock@x.com", "faux")
    assert "Trop de tentatives" in auth.authenticate("lock@x.com", "motdepasse1")[1]


def test_consultations_privacy_and_review():
    p, _ = auth.register("Pat", "pp@x.com", "motdepasse1")
    d, _ = auth.register("Doc", "dd@x.com", "motdepasse1", "medecin", auth.doctor_code())
    private = db.save_consultation(p["id"], "coeur", {"a": 1}, [], '{"x":1}', "eleve", 0.9, False)
    shared = db.save_consultation(p["id"], "coeur", {"a": 2}, [], '{"x":2}', "urgent", 0.95, True)
    ids = [r["id"] for r in db.shared_consultations()]
    assert shared in ids and private not in ids  # un médecin ne voit pas le privé
    db.review(private, d["id"], "tentative", "vu")  # relecture d'une consultation privée : sans effet
    assert db.get_consultation(private)["status"] == "nouveau"
    db.review(shared, d["id"], "À revoir sous 48 h", "suivi")
    c = db.get_consultation(shared)
    assert c["status"] == "suivi" and c["doctor_note"].startswith("À revoir") and c["doctor_name"] == "Doc"
    db.set_shared(private, p["id"], True)
    assert private in [r["id"] for r in db.shared_consultations()]
    db.delete_consultation(shared, 999999)  # autre patient : sans effet
    assert db.get_consultation(shared) is not None
    db.delete_consultation(shared, p["id"])
    assert db.get_consultation(shared) is None


def test_queue_order_urgent_first():
    p, _ = auth.register("Pat2", "p2@x.com", "motdepasse1")
    a = db.save_consultation(p["id"], "rein", {}, [], "{}", "faible", .1, True)
    b = db.save_consultation(p["id"], "rein", {}, [], "{}", "urgent", .9, True)
    order = [r["id"] for r in db.shared_consultations("nouveau")]
    assert order.index(b) < order.index(a)
