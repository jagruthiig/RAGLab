# Grounded answer generation

A retrieval-augmented generation pipeline supplies retrieved passages as evidence to a language model when it answers a question. The prompt should clearly separate the question from the retrieved evidence and instruct the model not to invent unsupported details.

A citation should point to the source passage that supports the associated claim. Merely including a source label in an answer does not prove that the cited passage entails the claim.

When the retrieved evidence is missing or insufficient, the system should say that it cannot answer from the available sources instead of filling the gap with an unsupported guess.

Retrieval quality and answer quality are related but different. A system may retrieve the right passage and still produce an inaccurate answer, or generate a plausible answer from incomplete evidence.
