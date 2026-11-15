from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
import uvicorn
import utils_image


app = FastAPI()
MOONEY_DIR = Path(__file__).resolve().parents[2] / "mooney"


BASE_DIR = Path(__file__).resolve().parent

@app.get("/", include_in_schema=False)
def read_root():
    return FileResponse(BASE_DIR / "index.html", media_type="text/html")


@app.get("/items/{item_id}")
def read_item(item_id: int, q: str = None):
    return {"item_id": item_id, "q": q}


@app.post(
    "/mooney/",
    summary="Create a Mooney image",
    description="Upload an image to generate a black-and-white Mooney image saved in the mooney folder.",
)
def api_for_mooney(
    image: UploadFile = File(...),
    resize: bool = Form(False),
    image_width: int = Form(400, gt=0),
    image_height: int = Form(400, gt=0),
    smooth_sigma: float = Form(6, gt=0),
    threshold_method: Literal["global_otsu", "local_otsu"] = Form("global_otsu"),
    output_dir: str = Form(str(MOONEY_DIR)),
):
    try:
        img = np.asarray(Image.open(image.file).convert("RGB"))
    except (UnidentifiedImageError, OSError) as error:
        raise HTTPException(
            status_code=400, detail="Uploaded file is not a valid image"
        ) from error

    filename = Path(image.filename or "upload").name
    result = apply_mooney_transform(
        img,
        filename,
        {
            "resize": resize,
            "image_size": (image_width, image_height),
            "smooth_sigma": smooth_sigma,
            "threshold_method": threshold_method,
            "output_dir": output_dir,
        },
    )
    return result

@app.post(
    "/mooney/batch/",
    summary="Create Mooney images in batch from a folder",
    description="Provide a folder path, then this endpoint will iterate through each image in the folder and convert it to a black-and-white Mooney image.",
)
def api_for_mooney_batch(
    folder_path: str = Form(...),
    resize: bool = Form(False),
    image_width: int = Form(400, gt=0),
    image_height: int = Form(400, gt=0),
    smooth_sigma: float = Form(6, gt=0),
    threshold_method: Literal["global_otsu", "local_otsu"] = Form("global_otsu"),
    output_dir: str = Form(str(MOONEY_DIR)),
):
    input_dir = Path(folder_path)
    if not input_dir.exists() or not input_dir.is_dir():
        raise HTTPException(
            status_code=400,
            detail=f"Folder path '{folder_path}' does not exist or is not a directory",
        )

    image_files = sorted(
        file_path
        for file_path in input_dir.iterdir()
        if file_path.is_file()
        and file_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
    )

    if not image_files:
        raise HTTPException(
            status_code=400,
            detail=f"No supported image files were found in '{folder_path}'",
        )

    results = []
    errors = []

    for image_path in image_files:
        try:
            with Image.open(image_path) as opened_image:
                img = np.asarray(opened_image.convert("RGB"))
        except (UnidentifiedImageError, OSError) as error:
            errors.append(
                {"filename": image_path.name, "error": "File is not a valid image"}
            )
            continue

        result = apply_mooney_transform(
            img,
            image_path.name,
            {
                "resize": resize,
                "image_size": (image_width, image_height),
                "smooth_sigma": smooth_sigma,
                "threshold_method": threshold_method,
                "output_dir": output_dir,
            },
        )
        results.append(result)

    return {
        "folder_path": str(input_dir),
        "processed_count": len(results),
        "processed": results,
        "errors": errors,
    }


@app.get("/mooney/{filename}", response_class=FileResponse)
def get_mooney_image(filename: str):
    image_path = MOONEY_DIR / Path(filename).name
    if image_path.parent != MOONEY_DIR or not image_path.is_file():
        raise HTTPException(status_code=404, detail="Mooney image not found")
    return FileResponse(image_path, media_type="image/png", filename=image_path.name)


def apply_mooney_transform(img, imgname, transformations):
    image_size = transformations.get("image_size", (400, 400))
    resize = transformations.get("resize", False)
    smooth_sigma = transformations.get("smooth_sigma", 6)
    threshold_method = transformations.get("threshold_method", "global_otsu")
    output_dir = transformations.get("output_dir", MOONEY_DIR)

    if len(img.shape) > 2:
        img = utils_image.rgb2gray(img)

    if resize:
        img = utils_image.resize_img(img, size=image_size)

    img = utils_image.gauss_filter(img, sigma=smooth_sigma)
    img, threshold = utils_image.threshold_img(img, method=threshold_method)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{Path(imgname).stem}_m.png"
    utils_image.save_img(np.asarray(img, dtype=np.uint8) * 255, str(output_path))

    return {
        "filename": output_path.name,
        "path": str(output_path),
        "image_url": f"/mooney/{output_path.name}",
        "threshold": float(threshold) if np.isscalar(threshold) else None,
        "threshold_method": threshold_method,
        "resize": resize,
        "smooth_sigma": smooth_sigma,
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)