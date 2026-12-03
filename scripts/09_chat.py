"""Step 9 - Chat with the assistant in the terminal.

Needs: Qdrant running (scripts/start_qdrant.ps1) and Ollama running with the model pulled
(ollama pull qwen3:4b).

    .venv\\Scripts\\python.exe scripts\\09_chat.py            # interactive
    .venv\\Scripts\\python.exe scripts\\09_chat.py --debug    # also shows the plan and the data
"""

import sys

from bdnb_rag import config
from bdnb_rag.assistant import Assistant
from bdnb_rag.llm import LLMError


def print_response(response, debug):
    print(f"\n{response.answer}\n")

    if response.sources:
        print("Sources :")
        for i, source in enumerate(response.sources, start=1):
            print(f"  [{i}] {source['titre']}  ({source['doc_id']})")
    if response.statistics:
        print(f"Requête SQL : {response.statistics['sql']}")
        print(f"Paramètres  : {response.statistics['parametres']}")
    if debug:
        print(f"\nPlan : {response.plan}")
    print(f"\n({response.intention}, {response.timings})")


def main():
    debug = "--debug" in sys.argv
    print(f"Assistant BDNB (Essonne) - modèle local {config.LLM_MODEL}. Tape 'q' pour quitter.")
    print("Chargement...")
    assistant = Assistant()

    while True:
        try:
            question = input("\nToi > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in ("q", "quit", "exit"):
            break
        if not question:
            continue
        print("Réflexion... (10 à 40 s sur CPU)")
        try:
            print_response(assistant.ask(question), debug)
        except LLMError as error:
            print(f"\n[ERREUR LLM] {error}")


if __name__ == "__main__":
    main()
