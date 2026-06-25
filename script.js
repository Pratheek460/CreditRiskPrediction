async function predict() {

    const data = {

        age: Number(document.getElementById("age").value),

        income: Number(document.getElementById("income").value),

        employment_years: Number(document.getElementById("employment_years").value),

        credit_score: Number(document.getElementById("credit_score").value),

        existing_loans: Number(document.getElementById("existing_loans").value),

        debt_ratio: Number(document.getElementById("debt_ratio").value),

        loan_amount: Number(document.getElementById("loan_amount").value),

        loan_term: Number(document.getElementById("loan_term").value),

        property_value: Number(document.getElementById("property_value").value),

        previous_defaults: Number(document.getElementById("previous_defaults").value)

    };

    const response = await fetch(
        "http://127.0.0.1:8000/predict",
        {
            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify(data)
        }
    );

    const result = await response.json();

    document.getElementById("result").innerHTML = `

        <h2>Prediction Result</h2>

        <h3>${result.approved ? "✅ APPROVED" : "❌ REJECTED"}</h3>

        <p>
        Approval Probability:
        ${(result.approval_probability * 100).toFixed(2)}%
        </p>

        <p>
        Risk Probability:
        ${(result.risk_probability * 100).toFixed(2)}%
        </p>

    `;

}