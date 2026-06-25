from pydantic import BaseModel


class CreditRequest(BaseModel):
    age: int
    income: float
    employment_years: int
    credit_score: int
    existing_loans: int
    debt_ratio: float
    loan_amount: float
    loan_term: int
    property_value: float
    previous_defaults: int