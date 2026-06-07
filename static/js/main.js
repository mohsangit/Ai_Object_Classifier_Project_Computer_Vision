function uploadImage() {
    const imageInput = document.getElementById("imageInput");
    const resultBox = document.getElementById("resultBox");
    const errorBox = document.getElementById("errorBox");
    const previewBox = document.getElementById("previewBox");
    const previewImage = document.getElementById("previewImage");

    resultBox.style.display = "none";
    errorBox.style.display = "none";
    previewBox.style.display = "none";

    if (imageInput.files.length === 0) {
        errorBox.innerText = "Please select an image first.";
        errorBox.style.display = "block";
        return;
    }

    const file = imageInput.files[0];

    const formData = new FormData();
    formData.append("image", file);

    const reader = new FileReader();

    reader.onload = function(e) {
        previewImage.src = e.target.result;
        previewBox.style.display = "block";
    };

    reader.readAsDataURL(file);

    fetch("/predict", {
        method: "POST",
        body: formData
    })
    .then(response => response.json())
    .then(data => {
        if (data.error) {
            errorBox.innerText = data.error;
            errorBox.style.display = "block";
            return;
        }

        document.getElementById("predictionText").innerText = data.prediction;
        document.getElementById("confidenceText").innerText = data.confidence;

        resultBox.style.display = "block";
    })
    .catch(error => {
        errorBox.innerText = "Something went wrong. Please try again.";
        errorBox.style.display = "block";
    });
}