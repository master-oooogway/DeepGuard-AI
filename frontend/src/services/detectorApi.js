import axios from "axios";

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL ||
  "http://127.0.0.1:8000/api"
).replace(/\/$/, "");

async function uploadMedia(file, field, endpoint) {
  const formData = new FormData();
  formData.append(field, file);

  const response = await axios.post(
    `${API_BASE_URL}/${endpoint}/`,
    formData, { timeout: 180000 }
  );

  return response.data;
}

export function analyzeImage(file) {
  return uploadMedia(file, "image", "predict");
}

export function analyzeVideo(file) {
  return uploadMedia(file, "video", "predict-video");
}

export function analyzeAudio(file) {
  return uploadMedia(file, "audio", "predict-audio");
}

export function analyzeMedia(file, mediaType) {
  if (mediaType === "video") return analyzeVideo(file);
  if (mediaType === "audio") return analyzeAudio(file);
  return analyzeImage(file);
}

