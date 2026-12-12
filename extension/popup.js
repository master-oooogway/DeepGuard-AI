const API = "https://deepguard-ai-api-trhz.onrender.com/api/predict/";

const fileInput = document.getElementById("file");
const preview = document.getElementById("preview");
const result = document.getElementById("result");
const button = document.getElementById("analyze");

let selectedFile = null;
let selectedUrl = null;
let objectUrl = null;

async function initialize() {
  const data = await chrome.storage.local.get("selectedImage");

  if (data.selectedImage) {
    selectedUrl = data.selectedImage;
    preview.src = selectedUrl;
    preview.hidden = false;
    await chrome.storage.local.remove("selectedImage");
  }
}

fileInput.addEventListener("change", () => {
  selectedFile = fileInput.files[0];
  selectedUrl = null;

  if (objectUrl) URL.revokeObjectURL(objectUrl);

  if (selectedFile) {
    objectUrl = URL.createObjectURL(selectedFile);
    preview.src = objectUrl;
    preview.hidden = false;
  }
});

button.addEventListener("click", async () => {
  button.disabled = true;
  result.textContent = "Analyzing image...";

  try {
    let file = selectedFile;

    if (!file && selectedUrl) {
      const response = await fetch(selectedUrl);

      if (!response.ok) {
        throw new Error("Unable to retrieve image.");
      }

      const blob = await response.blob();

      file = new File([blob], "image.jpg", {
        type: blob.type
      });
    }

    if (!file) {
      throw new Error("Please select an image.");
    }

    const form = new FormData();
    form.append("image", file);

    const response = await fetch(API, {
      method: "POST",
      body: form
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.error || "Analysis failed.");
    }

    const score = typeof data.fake_probability === "number"
      ? (data.fake_probability * 100).toFixed(1) + "%"
      : "Unavailable";

    result.textContent =
      "Assessment: " + data.assessment +
      "\nFake score: " + score +
      "\nModel: " + (data.model || "DeepGuard AI");

  } catch (error) {
    result.textContent = error.message +
      "\nYou can also upload a downloaded image manually.";
  } finally {
    button.disabled = false;
  }
});

initialize();

