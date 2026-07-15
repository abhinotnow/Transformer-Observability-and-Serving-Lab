const reviewBox = document.getElementById("review");
const predictBtn = document.getElementById("predictBtn");
const prediction = document.getElementById("prediction");
const modelSelect = document.getElementById("model");

predictBtn.addEventListener("click", predict);

async function predict() {
    const review = reviewBox.value;
    const model = modelSelect.value;

    prediction.textContent = "Predicting...";

    const response = await fetch(
        "http://127.0.0.1:8000/predict",
        {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                text: review,
                model: model
            })
        }
    );

    if (!response.ok) {
        prediction.textContent = "Something went wrong :(";
        return;
    }

    const data = await response.json();
    prediction.textContent = data.prediction;
}