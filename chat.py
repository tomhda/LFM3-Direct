"""Chat with LFM3-1.7B on the NPU engine."""
import argparse, ctypes, os, signal, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "engine"))
import numpy as np
from tokenizers import Tokenizer
from lfm3 import Copies, Engine

STOP, THINK, END_THINK = 124900, 124901, 124902
TOP_K, PENALTY = 50, 1.1
GRAY, NORMAL = ("\x1b[90m", "\x1b[0m") if sys.stdout.isatty() else ("", "")
if GRAY:
    os.system("")  # makes the Windows console accept the color codes


JAPANESE = ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3FF == 0x11  # the display language of Windows
say = lambda english, japanese: print(japanese if JAPANESE else english)


def sample(logits, seen, banned, rng, temperature, top_k=TOP_K, penalty=PENALTY):
    y = logits.copy()
    ids = np.fromiter(seen, int)
    y[ids] = np.where(y[ids] > 0, y[ids] / penalty, y[ids] * penalty)
    y[banned] = -np.inf
    if temperature == 0:
        return int(y.argmax())
    top = np.argpartition(y, -top_k)[-top_k:]
    p = np.exp((y[top] - y[top].max()) / temperature)
    return int(rng.choice(top, p=p / p.sum()))


class Chat:
    def __init__(self, engine, tok, args):
        self.engine, self.tok, self.args = engine, tok, args
        self.rng = np.random.default_rng(args.seed)
        self.copies = Copies()
        self.usual = 3.0  # how many guesses of the draft model were right lately
        self.turns = []  # the tokens of each question with its answer

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def answer(self, y, ids, limit, thinking):
        """The tokens behind `ids`, at most `limit`, without the end token. y: the logits behind `ids`"""
        temperature, seen, count = self.args.temperature, set(ids), 0
        banned = lambda: [THINK] if thinking else [THINK, END_THINK]
        new = [sample(y, seen, banned(), self.rng, temperature)]
        while True:
            for token in new:
                if token == STOP:
                    return
                yield token
                count += 1
                seen.add(token)
                thinking = thinking and token != END_THINK
            if count >= limit:
                return
            # The context has all tokens but the last one. Text that repeats an earlier part comes many tokens at a time.
            guesses = self.copies.draft(self.engine.tokens + [token], limit - count - 1)
            special = [i for i, t in enumerate(guesses) if t in (STOP, THINK, END_THINK)]  # the banned tokens change here
            guesses = guesses[:special[0]] if special else guesses
            draft = self.engine.draft_model
            if len(guesses) > 1 and (not draft or self.copies.right[self.copies.kind] >= self.usual):
                new = self.engine.follow(token, guesses, seen, banned(), temperature, TOP_K, PENALTY, self.rng)
                self.copies.check(len(new) - 1)
            elif draft:
                guesses, parents = self.engine.guesses(token, min(15, limit - count - 1), (STOP, THINK, END_THINK))
                new = self.engine.follow(token, guesses, seen, banned(), temperature, TOP_K, PENALTY, self.rng, parents)
                self.usual += (len(new) - 1 - self.usual) / 8
            else:
                new = [sample(self.engine.step(token), seen, banned(), self.rng, temperature)]

    def ask(self, question):
        args = self.args
        start = self.encode("<|startoftext|>")
        user = self.encode(f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n")
        think = [THINK, END_THINK] if args.no_think else [THINK]
        free = args.context - len(start + user + think)
        reserve = lambda part: min(args.max_tokens or args.context, args.context // part)  # tokens to keep for the answer
        room = free - reserve(4)
        if room < 0:
            say(f"[The question is too long. Shorten it by at least {-room} tokens]", f"[質問が長すぎます。{-room} トークン以上短くしてください]")
            return
        dropped, room = 0, free - reserve(4 if args.no_think else 2)
        while self.turns and sum(map(len, self.turns)) > room:
            del self.turns[0]
            dropped += 1
        ids = start + sum(self.turns, []) + user + think
        if dropped:
            say(f"[The conversation is too long. Removed the {dropped} oldest questions and answers]", f"[長くなったため、古いやり取りを {dropped} 件外しました]")

        begin = time.perf_counter()
        y = self.engine.read(ids)
        ready, count, part, thinking = time.perf_counter(), 0, [], not args.no_think
        shown = ""
        limit = min(args.max_tokens or args.context, args.context - len(ids))
        stopped, ended = [], True
        previous = signal.signal(signal.SIGINT, lambda *_: stopped.append(True))  # Ctrl+C ends the answer, not the program
        print(GRAY if thinking else "", end="")
        for token in self.answer(y, ids, limit, thinking):
            count += 1
            if token == END_THINK:
                print(NORMAL, end="\n\n", flush=True)
                part, shown, thinking = [], "", False
            else:
                part.append(token)
                text = self.tok.decode(part, skip_special_tokens=False)
                if not text.endswith("\ufffd"):  # wait for the rest of a multi-token character
                    print(text[len(shown):], end="", flush=True)
                    shown = text
            if stopped:
                break
        else:
            ended = count < limit
        done = time.perf_counter()
        signal.signal(signal.SIGINT, previous)
        # Earlier answers stay in the context without their thoughts, as in the chat template of the model.
        if not args.no_think:
            part = [] if thinking else self.encode(self.tok.decode(part, skip_special_tokens=False).strip())
        self.turns.append(user + [THINK, END_THINK] + part + self.encode("<|im_end|>\n"))
        print(NORMAL)
        if stopped:
            say("[Stopped]", "[停止しました]")
        elif not ended:
            say(f"[The answer reached the limit of {limit} tokens]", f"[上限の {limit} トークンに達したため、途中で終わりました]")
        speed = count / (done - ready)
        say(f"[prompt: {len(ids)} tokens ({self.engine.reused} already in the context), {ready - begin:.2f} s; answer: {count} tokens, {speed:.1f} tok/s]",
            f"[入力 {len(ids)} トークン（{self.engine.reused} トークンは前回の続き）、{ready - begin:.2f} 秒。生成 {count} トークン、{speed:.1f} tok/s]")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("question", nargs="*")
    p.add_argument("--no-think", action="store_true")
    p.add_argument("--max-tokens", type=int, help="default: until the context is full")
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--draft", action="store_true", help="guess with the draft model DFlash2: faster, needs more memory")
    args = p.parse_args()
    draft = ROOT / "local/draft.gguf" if args.draft else None
    for name, script in ("local/model.gguf", "download.py"), ("local/tokenizer.json", "download.py"), ("build/engine.dll", "download.py"), ("local/draft.gguf", "download.py --draft"):
        if not (ROOT / name).is_file() and (draft or name != "local/draft.gguf"):
            raise SystemExit(f"{name} is missing: python {script}")
    engine = Engine(context=args.context, drafts=not draft, draft_model=draft)
    chat = Chat(engine, Tokenizer.from_file(str(ROOT / "local/tokenizer.json")), args)
    if args.question:
        chat.ask(" ".join(args.question))
    else:
        say("An empty line ends the program, /new starts a new conversation, Ctrl+C stops an answer.", "空行で終了、/new で新しい会話、Ctrl+C で回答を止めます。")
        while True:
            print("\n> ", end="", flush=True)
            try:
                question = sys.stdin.readline().strip()
            except KeyboardInterrupt:
                break
            if not question:
                break
            if question == "/new":
                chat.turns = []
            else:
                chat.ask(question)
    engine.close()


if __name__ == "__main__":
    main()
