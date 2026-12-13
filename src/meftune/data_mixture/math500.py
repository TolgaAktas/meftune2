"""Question/reference adapters for math evaluation and policy prompts."""

from meftune.data_mixture.base import DatasetAdapter
from meftune.data_mixture.math_grading import MathConfig, MathGrading
from meftune.data_mixture.schema import ExcludedRecord, NormalizedRecord, SourceRecord


class QuestionDataset(DatasetAdapter):
    question_field = "problem"
    answer_field = "answer"
    id_field = "unique_id"

    def normalize(self, row):
        s = self.settings
        uid = row.get(self.id_field)
        question = row.get(self.question_field)
        if not isinstance(question, str) or not question.strip():
            raise ExcludedRecord(uid, "missing_question")
        problem = self.problem_key(question)
        uid = str(uid or problem)
        source = SourceRecord(
            adapter=s._target_,
            dataset_path=s.dataset_path,
            revision=s.revision,
            hf_subset=s.hf_subset,
            split=s.hf_split,
            uuid=uid,
            source=row.get("source") or s.dataset_path,
            dataset=s.dataset_path,
            subset=s.hf_subset or "",
            license=row.get("license"),
            url=row.get("url"),
            user_url=row.get("user_url"),
            username=row.get("username"),
        )
        return NormalizedRecord(
            self.sample_key(uid),
            problem,
            question,
            source,
            [{"role": "user", "content": question}],
            {"expected_answer": row.get(self.answer_field)},
        )

    def render_inputs(self, record, *, training):
        if training:
            raise ValueError("Source provides questions and references without an SFT demonstration")
        return [dict(message) for message in record.messages]


class Math500(MathGrading, QuestionDataset):
    settings_type = MathConfig
