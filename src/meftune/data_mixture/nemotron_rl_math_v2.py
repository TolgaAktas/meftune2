from dataclasses import replace

from meftune.data_mixture.math500 import QuestionDataset
from meftune.data_mixture.math_grading import MathConfig, MathGrading


class NemotronRLMath(MathGrading, QuestionDataset):
    settings_type = MathConfig
    question_field = "question"
    answer_field = "expected_answer"
    id_field = "uuid"

    def normalize(self, row):
        record = super().normalize(row)
        instruction = r"Your task is to find the solution to this math problem. Make sure your answer is inside \boxed{}."
        # Keep the original model prompt while matching shared questions against SFT and holdout groups.
        problem = record.problem.removeprefix(instruction).strip()
        return replace(record, problem=problem, problem_id=self.problem_key(problem))
