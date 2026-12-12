"""Local OCR extraction pipeline for images and scanned/hybrid PDF pages.

Designed to extract text locally using Pillow preprocessing, PyMuPDF PDF
rendering, and either ``pytesseract`` or ``easyocr``, with an optional
remote vision-OCR fallback callback when local OCR binaries are absent.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import io
import logging
import os
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence
import unicodedata


logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"})
PDF_EXTENSIONS = frozenset({".pdf"})
SUPPORTED_OCR_EXTENSIONS = IMAGE_EXTENSIONS | PDF_EXTENSIONS

_TESSERACT_LANG_MAP: dict[str, str] = {
    "en": "eng",
    "eng": "eng",
    "ar": "ara",
    "ara": "ara",
    "fr": "fra",
    "fra": "fra",
    "de": "deu",
    "deu": "deu",
    "es": "spa",
    "spa": "spa",
}

_EASYOCR_LANG_MAP: dict[str, str] = {
    "en": "en",
    "eng": "en",
    "ar": "ar",
    "ara": "ar",
    "fr": "fr",
    "fra": "fr",
    "de": "de",
    "deu": "de",
    "es": "es",
    "spa": "es",
}


class OCRError(RuntimeError):
    """Base error raised by the OCR pipeline."""


class MissingOCRDependencyError(OCRError):
    """Raised when Pillow, PyMuPDF, or an OCR backend is unavailable."""


class OCRExtractionError(OCRError):
    """Raised when an image or PDF cannot be opened or processed."""


@dataclass(slots=True)
class OCRRecord:
    """Structured OCR result ready for RAG ingestion and citation tracking."""

    source_file: str
    page_or_frame: int
    modality: Literal["ocr_image", "ocr_pdf_page"]
    extracted_text: str
    confidence: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the OCR record to a plain dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OCRRecord:
        """Reconstruct an :class:`OCRRecord` from a dictionary."""
        modality = str(data.get("modality", "ocr_image"))
        if modality not in {"ocr_image", "ocr_pdf_page"}:
            raise ValueError(f"Unsupported OCR modality: {modality!r}")
        return cls(
            source_file=str(data["source_file"]),
            page_or_frame=int(data.get("page_or_frame", 1)),
            modality=modality,  # type: ignore[arg-type]
            extracted_text=str(data.get("extracted_text", "")),
            confidence=(
                float(data["confidence"]) if data.get("confidence") is not None else None
            ),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(slots=True)
class OCRConfig:
    """Configuration options for image preprocessing and OCR execution."""

    engine: Literal["auto", "pytesseract", "easyocr"] = "auto"
    languages: tuple[str, ...] = ("en", "ar")
    pdf_dpi: int = 150
    min_image_dim: int = 1200
    max_upscale_dim: int = 3200
    enable_preprocessing: bool = True
    enable_denoise: bool = False
    contrast_factor: float = 1.35
    binarize_threshold: int | None = None
    apply_otsu_threshold: bool = True
    tesseract_cmd: str | None = None
    tesseract_config: str = "--oem 3 --psm 6"
    min_native_text_chars: int = 40
    ocr_pages_with_images: bool = False
    gpu: bool = False

    @classmethod
    def from_env(cls) -> OCRConfig:
        """Build an :class:`OCRConfig` from environment variables if present."""
        engine = (os.getenv("OCR_ENGINE") or "auto").strip().lower()
        if engine not in {"auto", "pytesseract", "easyocr"}:
            engine = "auto"

        raw_langs = (os.getenv("OCR_LANGUAGES") or "en,ar").strip()
        languages = tuple(part.strip().lower() for part in raw_langs.split(",") if part.strip()) or ("en", "ar")

        raw_dpi = os.getenv("OCR_PDF_DPI")
        pdf_dpi = int(raw_dpi) if raw_dpi and raw_dpi.isdigit() else 150

        tesseract_cmd = os.getenv("TESSERACT_CMD") or None
        gpu = (os.getenv("OCR_USE_GPU") or "false").strip().lower() in {"1", "true", "yes"}

        return cls(
            engine=engine,  # type: ignore[arg-type]
            languages=languages,
            pdf_dpi=max(72, pdf_dpi),
            tesseract_cmd=tesseract_cmd,
            gpu=gpu,
        )


class OCRProcessor:
    """Extracts text from standalone images and scanned/image-based PDF pages."""

    def __init__(
        self,
        config: OCRConfig | None = None,
        *,
        vision_fallback: Callable[[bytes, str], str] | None = None,
    ) -> None:
        self.config = config or OCRConfig.from_env()
        self.vision_fallback = vision_fallback
        self._resolved_engine: Literal["pytesseract", "easyocr", "vision_api"] | None = None
        self._easyocr_reader: Any = None

    @staticmethod
    def _import_pillow() -> tuple[Any, Any, Any, Any]:
        try:
            from PIL import Image, ImageEnhance, ImageFilter, ImageOps
        except ImportError as exc:
            raise MissingOCRDependencyError(
                "Pillow is required for image preprocessing. Install with `pip install Pillow`."
            ) from exc
        return Image, ImageEnhance, ImageFilter, ImageOps

    @staticmethod
    def _import_pymupdf() -> Any:
        try:
            import fitz
        except ImportError as exc:
            raise MissingOCRDependencyError(
                "PyMuPDF (fitz) is required to render PDF pages for OCR. "
                "Install with `pip install PyMuPDF`."
            ) from exc
        return fitz

    def _resolve_engine(self) -> Literal["pytesseract", "easyocr", "vision_api"]:
        if self._resolved_engine is not None:
            return self._resolved_engine

        choice = self.config.engine
        if choice == "pytesseract":
            self._ensure_pytesseract()
            self._resolved_engine = "pytesseract"
            return "pytesseract"

        if choice == "easyocr":
            self._ensure_easyocr()
            self._resolved_engine = "easyocr"
            return "easyocr"

        try:
            self._ensure_pytesseract()
            self._resolved_engine = "pytesseract"
            return "pytesseract"
        except MissingOCRDependencyError:
            pass

        try:
            self._ensure_easyocr()
            self._resolved_engine = "easyocr"
            return "easyocr"
        except MissingOCRDependencyError as exc:
            if self.vision_fallback is not None:
                logger.info("No local OCR backend found; falling back to vision_fallback.")
                self._resolved_engine = "vision_api"
                return "vision_api"
            raise MissingOCRDependencyError(
                "No local OCR backend is available. Install either `pytesseract` (plus the "
                "system Tesseract binary) or `easyocr`."
            ) from exc

    def active_engine_name(self) -> str:
        """Return the resolved OCR engine name or 'unavailable' without raising."""
        try:
            return self._resolve_engine()
        except MissingOCRDependencyError:
            return "unavailable"

    def _ensure_pytesseract(self) -> Any:
        try:
            import pytesseract
        except ImportError as exc:
            raise MissingOCRDependencyError(
                "pytesseract is not installed. Install with `pip install pytesseract`."
            ) from exc

        if self.config.tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = self.config.tesseract_cmd

        try:
            pytesseract.get_tesseract_version()
        except Exception as exc:
            raise MissingOCRDependencyError(
                "pytesseract is installed, but the Tesseract OCR system binary could not be executed. "
                "Install Tesseract OCR or set TESSERACT_CMD."
            ) from exc
        return pytesseract

    def _resolve_languages(self, engine: Literal["pytesseract", "easyocr", "vision_api"]) -> list[str]:
        """Map configured language codes to engine-specific codes (e.g. en/ar <-> eng/ara)."""
        if engine == "vision_api":
            return list(self.config.languages)
        lang_map = _TESSERACT_LANG_MAP if engine == "pytesseract" else _EASYOCR_LANG_MAP
        resolved: list[str] = []
        for raw in self.config.languages:
            code = lang_map.get(raw.strip().lower(), raw.strip().lower())
            if code and code not in resolved:
                resolved.append(code)
        return resolved or (["eng", "ara"] if engine == "pytesseract" else ["en", "ar"])

    @staticmethod
    def _normalize_ocr_text(text: str) -> str:
        """Normalize Arabic presentation forms/ligatures (NFKC) and clean whitespace."""
        if not text:
            return ""
        normalized = unicodedata.normalize("NFKC", text)
        normalized = normalized.replace("\u200e", "").replace("\u200f", "")
        return normalized.strip()

    def _ensure_easyocr(self) -> Any:
        if self._easyocr_reader is not None:
            return self._easyocr_reader
        try:
            import easyocr
        except ImportError as exc:
            raise MissingOCRDependencyError(
                "easyocr is not installed. Install with `pip install easyocr`."
            ) from exc

        easyocr_langs = self._resolve_languages("easyocr")
        try:
            self._easyocr_reader = easyocr.Reader(
                easyocr_langs,
                gpu=self.config.gpu,
                verbose=False,
            )
        except Exception as exc:
            raise OCRExtractionError(
                f"Failed to initialize EasyOCR reader for languages {easyocr_langs}: {exc}"
            ) from exc
        return self._easyocr_reader

    def preprocess_image(self, image: Any) -> Any:
        """Apply orientation correction, upscaling, grayscale, contrast, and thresholding."""
        Image, ImageEnhance, ImageFilter, ImageOps = self._import_pillow()

        img = ImageOps.exif_transpose(image)

        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            img = Image.alpha_composite(background, rgba).convert("RGB")

        if not self.config.enable_preprocessing:
            return img.convert("RGB") if img.mode not in ("RGB", "L") else img

        gray = img.convert("L")

        width, height = gray.size
        max_dim = max(width, height)
        min_dim = min(width, height)
        if max_dim > 1600:
            scale = 1600.0 / float(max_dim)
            new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
            resample = getattr(Image, "Resampling", Image).LANCZOS
            gray = gray.resize(new_size, resample=resample)
        elif 0 < min_dim < self.config.min_image_dim:
            scale = min(
                self.config.min_image_dim / float(min_dim),
                self.config.max_upscale_dim / float(max(width, height)),
                3.0,
            )
            if scale > 1.05:
                new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
                resample = getattr(Image, "Resampling", Image).LANCZOS
                gray = gray.resize(new_size, resample=resample)

        gray = ImageOps.autocontrast(gray, cutoff=1)
        if self.config.contrast_factor != 1.0:
            gray = ImageEnhance.Contrast(gray).enhance(self.config.contrast_factor)

        if self.config.enable_denoise:
            gray = gray.filter(ImageFilter.MedianFilter(size=3))
        gray = gray.filter(ImageFilter.SHARPEN)

        threshold = self.config.binarize_threshold
        if threshold is None and self.config.apply_otsu_threshold:
            threshold = self._compute_otsu_threshold(gray)

        if threshold is not None:
            gray = gray.point(lambda px: 255 if px > threshold else 0, mode="L")

        return gray

    @staticmethod
    def _compute_otsu_threshold(gray_image: Any) -> int | None:
        """Compute an Otsu binarization threshold from a grayscale histogram."""
        histogram = gray_image.histogram()
        if not histogram or len(histogram) < 256:
            return None

        total = sum(histogram[:256])
        if total == 0:
            return None

        sum_total = sum(i * histogram[i] for i in range(256))
        sum_bg = 0.0
        weight_bg = 0
        max_variance = -1.0
        best_threshold = 128

        for t in range(256):
            weight_bg += histogram[t]
            if weight_bg == 0:
                continue
            weight_fg = total - weight_bg
            if weight_fg == 0:
                break

            sum_bg += t * histogram[t]
            mean_bg = sum_bg / weight_bg
            mean_fg = (sum_total - sum_bg) / weight_fg
            between_variance = weight_bg * weight_fg * ((mean_bg - mean_fg) ** 2)
            if between_variance > max_variance:
                max_variance = between_variance
                best_threshold = t

        return best_threshold

    def _run_ocr_on_image(self, image: Any) -> tuple[str, float | None, dict[str, Any]]:
        engine = self._resolve_engine()
        orig_size = getattr(image, "size", None)

        if engine == "vision_api":
            assert self.vision_fallback is not None
            Image, _, _, _ = self._import_pillow()
            rgb = image.convert("RGB") if image.mode not in ("RGB", "L") else image
            max_dim = max(rgb.size)
            if max_dim > 1600:
                scale = 1600.0 / float(max_dim)
                new_size = (max(1, int(rgb.width * scale)), max(1, int(rgb.height * scale)))
                resample = getattr(Image, "Resampling", Image).LANCZOS
                rgb = rgb.resize(new_size, resample=resample)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=85)
            text = self.vision_fallback(buf.getvalue(), "image/jpeg")
            meta: dict[str, Any] = {
                "ocr_engine": "vision_api",
                "original_size": list(orig_size) if orig_size else None,
                "processed_size": list(orig_size) if orig_size else None,
                "languages": self._resolve_languages(engine),
            }
            return self._normalize_ocr_text(text), None, meta

        processed = self.preprocess_image(image)
        proc_size = getattr(processed, "size", None)

        if engine == "pytesseract":
            text, confidence = self._ocr_with_pytesseract(processed)
        else:
            text, confidence = self._ocr_with_easyocr(processed)

        meta = {
            "ocr_engine": engine,
            "original_size": list(orig_size) if orig_size else None,
            "processed_size": list(proc_size) if proc_size else None,
            "languages": self._resolve_languages(engine),
        }
        return self._normalize_ocr_text(text), confidence, meta

    def _ocr_with_pytesseract(self, image: Any) -> tuple[str, float | None]:
        pytesseract = self._ensure_pytesseract()
        tesseract_langs = self._resolve_languages("pytesseract")
        lang_str = "+".join(tesseract_langs)

        try:
            data = pytesseract.image_to_data(
                image,
                lang=lang_str,
                config=self.config.tesseract_config,
                output_type=pytesseract.Output.DICT,
            )
        except Exception as exc:
            err_lower = str(exc).lower()
            if "failed loading language" in err_lower or "tessdata" in err_lower:
                raise OCRExtractionError(
                    f"Tesseract failed to load language data '{lang_str}'. "
                    "Ensure Arabic & English traineddata are installed (e.g., `tesseract-ocr-eng` "
                    "and `tesseract-ocr-ara`)."
                ) from exc
            text = pytesseract.image_to_string(
                image,
                lang=lang_str,
                config=self.config.tesseract_config,
            )
            return self._normalize_ocr_text(text), None

        lines: dict[tuple[int, int, int], list[str]] = {}
        confidences: list[float] = []

        texts = data.get("text") or []
        confs = data.get("conf") or []
        blocks = data.get("block_num") or [0] * len(texts)
        pars = data.get("par_num") or [0] * len(texts)
        line_nums = data.get("line_num") or [0] * len(texts)

        for idx, word in enumerate(texts):
            cleaned = str(word).strip()
            if not cleaned:
                continue
            key = (int(blocks[idx]), int(pars[idx]), int(line_nums[idx]))
            lines.setdefault(key, []).append(cleaned)
            if idx < len(confs):
                try:
                    conf_val = float(confs[idx])
                    if conf_val >= 0:
                        confidences.append(min(1.0, conf_val / 100.0))
                except (TypeError, ValueError):
                    pass

        reconstructed = "\n".join(" ".join(words) for words in lines.values()).strip()
        if not reconstructed:
            reconstructed = pytesseract.image_to_string(
                image,
                lang=lang_str,
                config=self.config.tesseract_config,
            ).strip()

        mean_conf = (
            round(sum(confidences) / len(confidences), 4) if confidences else None
        )
        return self._normalize_ocr_text(reconstructed), mean_conf

    def _ocr_with_easyocr(self, image: Any) -> tuple[str, float | None]:
        reader = self._ensure_easyocr()
        try:
            import numpy as np
        except ImportError as exc:
            raise MissingOCRDependencyError(
                "numpy is required when using EasyOCR. Install with `pip install numpy`."
            ) from exc

        arr = np.array(image)
        results = reader.readtext(arr, detail=1)
        texts: list[str] = []
        confidences: list[float] = []

        for item in results:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            text = self._normalize_ocr_text(str(item[1]))
            if text:
                texts.append(text)
            if len(item) >= 3 and item[2] is not None:
                try:
                    confidences.append(max(0.0, min(1.0, float(item[2]))))
                except (TypeError, ValueError):
                    pass

        mean_conf = (
            round(sum(confidences) / len(confidences), 4) if confidences else None
        )
        return "\n".join(texts).strip(), mean_conf

    def process_image(self, path: str | Path) -> list[OCRRecord]:
        """Extract OCR text from a standalone image file (supports multi-frame TIFF/WEBP)."""
        Image, _, _, _ = self._import_pillow()
        file_path = Path(path)
        if not file_path.is_file():
            raise OCRExtractionError(f"Image file not found: {file_path}")

        records: list[OCRRecord] = []
        try:
            with Image.open(file_path) as img:
                n_frames = int(getattr(img, "n_frames", 1))
                for frame_idx in range(n_frames):
                    if n_frames > 1:
                        img.seek(frame_idx)
                    frame_copy = img.copy()
                    text, confidence, meta = self._run_ocr_on_image(frame_copy)
                    meta["total_frames"] = n_frames
                    records.append(
                        OCRRecord(
                            source_file=str(file_path),
                            page_or_frame=frame_idx + 1,
                            modality="ocr_image",
                            extracted_text=text,
                            confidence=confidence,
                            metadata=meta,
                        )
                    )
        except MissingOCRDependencyError:
            raise
        except Exception as exc:
            raise OCRExtractionError(f"Failed to OCR image '{file_path}': {exc}") from exc

        return records

    def process_pdf(self, path: str | Path, *, force_ocr: bool = False) -> list[OCRRecord]:
        """Render and OCR scanned or image-containing pages of a PDF document."""
        Image, _, _, _ = self._import_pillow()
        fitz = self._import_pymupdf()
        file_path = Path(path)
        if not file_path.is_file():
            raise OCRExtractionError(f"PDF file not found: {file_path}")

        records: list[OCRRecord] = []
        try:
            doc = fitz.open(file_path)
        except Exception as exc:
            raise OCRExtractionError(f"Unable to open PDF '{file_path}': {exc}") from exc

        try:
            if getattr(doc, "is_encrypted", False):
                if not doc.authenticate(""):
                    raise OCRExtractionError(
                        f"PDF '{file_path}' is password-protected and cannot be OCR'd."
                    )

            zoom = self.config.pdf_dpi / 72.0
            matrix = fitz.Matrix(zoom, zoom)

            for page_index in range(len(doc)):
                page = doc.load_page(page_index)
                native_text = (page.get_text("text") or "").strip()
                has_images = len(page.get_images(full=False)) > 0

                should_ocr = (
                    force_ocr
                    or len(native_text) < self.config.min_native_text_chars
                    or (self.config.ocr_pages_with_images and has_images)
                )
                if not should_ocr:
                    continue

                pixmap = page.get_pixmap(matrix=matrix, alpha=False)
                pil_img = Image.frombytes(
                    "RGB", [pixmap.width, pixmap.height], pixmap.samples
                )
                text, confidence, meta = self._run_ocr_on_image(pil_img)
                meta.update(
                    {
                        "pdf_dpi": self.config.pdf_dpi,
                        "native_text_chars": len(native_text),
                        "page_had_embedded_images": has_images,
                        "forced_ocr": force_ocr,
                    }
                )
                records.append(
                    OCRRecord(
                        source_file=str(file_path),
                        page_or_frame=page_index + 1,
                        modality="ocr_pdf_page",
                        extracted_text=text,
                        confidence=confidence,
                        metadata=meta,
                    )
                )
        except MissingOCRDependencyError:
            raise
        except OCRExtractionError:
            raise
        except Exception as exc:
            raise OCRExtractionError(f"Failed to OCR PDF '{file_path}': {exc}") from exc
        finally:
            doc.close()

        return records

    def process_file(self, path: str | Path, *, force_ocr: bool = False) -> list[OCRRecord]:
        """Dispatch a single image or PDF file to the appropriate OCR routine."""
        file_path = Path(path)
        ext = file_path.suffix.lower()
        if ext in IMAGE_EXTENSIONS:
            return self.process_image(file_path)
        if ext in PDF_EXTENSIONS:
            return self.process_pdf(file_path, force_ocr=force_ocr)
        raise OCRExtractionError(
            f"Unsupported file extension '{ext}' for OCR ({file_path}). "
            f"Supported: {sorted(SUPPORTED_OCR_EXTENSIONS)}"
        )

    def process_paths(
        self,
        paths: Sequence[str | Path],
        *,
        recursive: bool = True,
        force_ocr: bool = False,
        strict: bool = False,
    ) -> list[OCRRecord]:
        """Process a collection of files and/or directories into OCR records."""
        discovered = self._discover_files(paths, recursive=recursive)
        all_records: list[OCRRecord] = []

        for file_path in discovered:
            try:
                all_records.extend(self.process_file(file_path, force_ocr=force_ocr))
            except MissingOCRDependencyError:
                raise
            except OCRError as exc:
                if strict:
                    raise
                logger.warning("Skipping unreadable OCR input '%s': %s", file_path, exc)

        return all_records

    @staticmethod
    def _discover_files(paths: Sequence[str | Path], *, recursive: bool) -> list[Path]:
        files: list[Path] = []
        seen: set[Path] = set()
        for raw in paths:
            p = Path(raw)
            if p.is_file():
                if p.suffix.lower() in SUPPORTED_OCR_EXTENSIONS and p not in seen:
                    seen.add(p)
                    files.append(p)
            elif p.is_dir():
                iterator = p.rglob("*") if recursive else p.glob("*")
                for child in sorted(iterator):
                    if (
                        child.is_file()
                        and child.suffix.lower() in SUPPORTED_OCR_EXTENSIONS
                        and child not in seen
                    ):
                        seen.add(child)
                        files.append(child)
            else:
                logger.warning("OCR path does not exist: %s", p)
        return files
