
import os
import re
import hmac
import fcntl
from pathlib import Path
from typing import List

import numpy as np

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    Form,
    Header,
    HTTPException,
    Depends,
)

from app.config import (
    OUTPUT_DB_PATH,
    MAX_EMPLOYEES_PER_BATCH,
    VALID_EXTS,
)

from app.face_registration import register_employee


app = FastAPI(
    title="Face Registration Service",
    description="YuNet + SFace face registration and embedding API",
    version="1.0.0",
)

MAX_IMAGE_SIZE = 10 * 1024 * 1024  # 10 MB per image


# --------------------------------------------------
# API KEY AUTHENTICATION
# --------------------------------------------------

def verify_api_key(x_api_key: str = Header(default="")):
    expected_key = os.getenv("REGISTRATION_API_KEY")

    if not expected_key:
        raise HTTPException(
            status_code=503,
            detail="Registration API key is not configured.",
        )

    if not hmac.compare_digest(x_api_key, expected_key):
        raise HTTPException(
            status_code=401,
            detail="Invalid API key.",
        )


# --------------------------------------------------
# EMBEDDING DATABASE HELPERS
# --------------------------------------------------

def read_embeddings_database():
    output_path = Path(OUTPUT_DB_PATH)

    if not output_path.exists():
        return {}

    lock_path = output_path.with_suffix(
        output_path.suffix + ".lock"
    )

    lock_path.parent.mkdir(parents=True, exist_ok=True)

    with open(lock_path, "a+b") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_SH)

        try:
            with np.load(output_path, allow_pickle=False) as data:
                return {
                    key: data[key].copy()
                    for key in data.files
                }
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def validate_employee_code(employee_code: str):
    employee_code = employee_code.strip()

    if not re.fullmatch(r"[A-Za-z0-9_-]{1,50}", employee_code):
        raise HTTPException(
            status_code=400,
            detail="Invalid employee code.",
        )

    return employee_code


# --------------------------------------------------
# ROOT
# --------------------------------------------------

@app.get("/")
async def root():
    return {
        "success": True,
        "message": "Face Registration Service is running",
        "version": "1.0.0",
    }


# --------------------------------------------------
# HEALTH
# --------------------------------------------------

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "service": "face-registration",
    }


# --------------------------------------------------
# REGISTER EMPLOYEE
# --------------------------------------------------

@app.post("/register")
async def register_face(
    employee_code: str = Form(...),
    files: List[UploadFile] = File(...),
    replace_existing: bool = Form(False),
    _: None = Depends(verify_api_key),
):
    employee_code = validate_employee_code(employee_code)

    if not files:
        raise HTTPException(
            status_code=400,
            detail="Upload at least one face image.",
        )

    if len(files) > MAX_EMPLOYEES_PER_BATCH:
        raise HTTPException(
            status_code=400,
            detail=f"Maximum {MAX_EMPLOYEES_PER_BATCH} images allowed per registration.",
        )

    image_bytes_list = []

    try:
        for file in files:
            extension = Path(file.filename or "").suffix.lower()

            if extension not in VALID_EXTS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported image format: {extension}",
                )

            image_bytes = await file.read(MAX_IMAGE_SIZE + 1)

            if not image_bytes:
                raise HTTPException(
                    status_code=400,
                    detail=f"Empty image: {file.filename}",
                )

            if len(image_bytes) > MAX_IMAGE_SIZE:
                raise HTTPException(
                    status_code=413,
                    detail=f"Image exceeds 10 MB: {file.filename}",
                )

            image_bytes_list.append(image_bytes)

        result = register_employee(
            employee_code=employee_code,
            image_bytes_list=image_bytes_list,
            replace_existing=replace_existing,
        )

        return {
            "success": True,
            "message": "Face registered successfully.",
            **result,
        }

    except HTTPException:
        raise

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc),
        )

    except Exception:
        # Detailed exception remains in server logs.
        import logging
        logging.exception("Face registration failed")

        raise HTTPException(
            status_code=500,
            detail="Face registration failed. Check server logs.",
        )

    finally:
        for file in files:
            await file.close()


# --------------------------------------------------
# FETCH ALL EMBEDDINGS
# --------------------------------------------------

@app.get("/embeddings")
async def get_all_embeddings(
    _: None = Depends(verify_api_key),
):
    try:
        database = read_embeddings_database()

        return {
            "success": True,
            "total_registered": len(database),
            "embeddings": {
                employee_code: embedding.astype(float).tolist()
                for employee_code, embedding in database.items()
            },
        }

    except Exception:
        import logging
        logging.exception("Unable to fetch embeddings")

        raise HTTPException(
            status_code=500,
            detail="Unable to read embeddings database.",
        )


# --------------------------------------------------
# FETCH ONE EMPLOYEE EMBEDDING
# --------------------------------------------------

@app.get("/embeddings/{employee_code}")
async def get_employee_embedding(
    employee_code: str,
    _: None = Depends(verify_api_key),
):
    employee_code = validate_employee_code(employee_code)

    try:
        database = read_embeddings_database()

        if employee_code not in database:
            raise HTTPException(
                status_code=404,
                detail=f"No face embedding found for {employee_code}.",
            )

        embedding = database[employee_code]

        return {
            "success": True,
            "employee_code": employee_code,
            "embedding_dimension": int(embedding.size),
            "embedding": embedding.astype(float).tolist(),
        }

    except HTTPException:
        raise

    except Exception:
        import logging
        logging.exception("Unable to fetch employee embedding")

        raise HTTPException(
            status_code=500,
            detail="Unable to read employee embedding.",
        )


# --------------------------------------------------
# FETCH REGISTERED EMPLOYEE CODES
# --------------------------------------------------

@app.get("/employees")
async def get_registered_employees(
    _: None = Depends(verify_api_key),
):
    database = read_embeddings_database()

    return {
        "success": True,
        "total_registered": len(database),
        "employees": list(database.keys()),
    }
