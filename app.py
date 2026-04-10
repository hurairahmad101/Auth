from fastapi import FastAPI, HTTPException, Depends, Request, Header
from sqlalchemy import create_engine, Column, Integer, String, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from jose import jwt
from pydantic import BaseModel
from datetime import datetime, timedelta
from typing import Optional
import hashlib
import hmac
import json

# --- App Setup ---
app = FastAPI()

SECRET_KEY = "SUPERSECRETKEY"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30
WEBHOOK_SECRET = "MY_WEBHOOK_SECRET"

# --- Database Setup ---
SQLALCHEMY_DATABASE_URL = "sqlite:///./site.db"
engine = create_engine(SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# --- DB Model ---
class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(20), unique=True, nullable=False)
    password = Column(String(60), nullable=False)
    is_paid = Column(Boolean, default=False)
    plan = Column(String(20), default="free")

Base.metadata.create_all(bind=engine)

# --- Pydantic Schemas ---
class UserRequest(BaseModel):
    username: str
    password: str

class UserUpdateRequest(BaseModel):
    username: Optional[str] = None
    password: Optional[str] = None
    plan: Optional[str] = None

# --- DB Dependency ---
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# --- JWT Helper ---
def create_access_token(identity: str):
    expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    return jwt.encode({"sub": identity, "exp": expire}, SECRET_KEY, algorithm=ALGORITHM)

# --- Webhook Signature Verifier ---
def verify_signature(payload: bytes, signature: str) -> bool:
    expected = hmac.new(
        key=WEBHOOK_SECRET.encode(),
        msg=payload,
        digestmod=hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(expected, signature)

# ============================================================
#                        ROUTES
# ============================================================

# --- Home ---
@app.get("/")
def home():
    return {"message": "API is running"}


# ============================================================
#                     AUTH ROUTES
# ============================================================

# POST /register
@app.post("/register", status_code=201)
def register(user: UserRequest, db: Session = Depends(get_db)):
    if not user.username or not user.password:
        raise HTTPException(status_code=400, detail="Username and password are required")

    existing = db.query(User).filter(User.username == user.username).first()
    if existing:
        raise HTTPException(status_code=400, detail="Username already exists")

    new_user = User(username=user.username, password=user.password)
    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    return {"message": "User registered successfully", "id": new_user.id}

# POST /login
@app.post("/login")
def login(user: UserRequest, db: Session = Depends(get_db)):
    db_user = db.query(User).filter(User.username == user.username).first()

    if not db_user or db_user.password != user.password:
        raise HTTPException(status_code=401, detail="Invalid credentials")

    access_token = create_access_token(identity=str(db_user.id))
    return {"access_token": access_token}


@app.get("/users")
def get_all_users(db: Session = Depends(get_db)):
    users = db.query(User).all()
    return [
        {
            "id": u.id,
            "username": u.username,
            "is_paid": u.is_paid,
            "plan": u.plan
        }
        for u in users
    ]

@app.get("/users/{user_id}")
def get_user(user_id: int, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return {
        "id": user.id,
        "username": user.username,
        "is_paid": user.is_paid,
        "plan": user.plan
    }

@app.put("/users/{user_id}")
def update_user(user_id: int, user: UserRequest, db: Session = Depends(get_db)):
    db_user = db.query(User).filter(User.id == user_id).first()
    if not db_user:
        raise HTTPException(status_code=404, detail="User not found")

    existing = db.query(User).filter(User.username == user.username, User.id != user_id).first()
    if existing:
        raise HTTPException(status_code=400, detail="Username already taken")

    db_user.username = user.username
    db_user.password = user.password
    db.commit()
    db.refresh(db_user)
    return {"message": "User updated successfully", "id": db_user.id, "username": db_user.username}

@app.patch("/users/{user_id}")
def partial_update_user(user_id: int, user: UserUpdateRequest, db: Session = Depends(get_db)):
    db_user = db.query(User).filter(User.id == user_id).first()
    if not db_user:
        raise HTTPException(status_code=404, detail="User not found")

    if user.username:
        existing = db.query(User).filter(User.username == user.username, User.id != user_id).first()
        if existing:
            raise HTTPException(status_code=400, detail="Username already taken")
        db_user.username = user.username

    if user.password:
        db_user.password = user.password

    if user.plan:
        db_user.plan = user.plan

    db.commit()
    db.refresh(db_user)
    return {"message": "User partially updated", "id": db_user.id, "username": db_user.username}

@app.delete("/users/{user_id}")
def delete_user(user_id: int, db: Session = Depends(get_db)):
    db_user = db.query(User).filter(User.id == user_id).first()
    if not db_user:
        raise HTTPException(status_code=404, detail="User not found")

    db.delete(db_user)
    db.commit()
    return {"message": f"User {db_user.username} deleted successfully"}



@app.post("/webhook")
async def webhook_listener(
    request: Request,
    db: Session = Depends(get_db),
    x_signature: str = Header(None)
):
    payload = await request.body()

    if x_signature:
        if not verify_signature(payload, x_signature):
            raise HTTPException(status_code=401, detail="Invalid signature")

    try:
        data = json.loads(payload)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON payload")

    event_type = data.get("event")

    if event_type == "payment_success":
        username = data.get("username")
        plan = data.get("plan", "pro")

        user = db.query(User).filter(User.username == username).first()
        if not user:
            raise HTTPException(status_code=404, detail="User not found")

        user.is_paid = True
        user.plan = plan
        db.commit()
        print(f"User {username} upgraded to {plan} plan")
        return {"message": f"User {username} upgraded to {plan} plan"}

    elif event_type == "payment_failed":
        username = data.get("username")
        user = db.query(User).filter(User.username == username).first()
        if not user:
            raise HTTPException(status_code=404, detail="User not found")

        user.is_paid = False
        user.plan = "free"
        db.commit()
        print(f"Payment failed for user {username}")
        return {"message": f"Payment failed for user {username}"}

    elif event_type == "user_deleted":
        username = data.get("username")
        user = db.query(User).filter(User.username == username).first()
        if user:
            db.delete(user)
            db.commit()
        print(f"User {username} deleted")
        return {"message": f"User {username} deleted"}

    else:
        print(f"Unhandled event type: {event_type}")
        return {"message": f"Unhandled event type: {event_type}"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)