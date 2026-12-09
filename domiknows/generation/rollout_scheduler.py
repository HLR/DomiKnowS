"""Batch inference requests across independent simulator episodes."""

from collections.abc import Callable, Generator, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import batched
from typing import TypeVar

from .rollouts import RolloutCase, RolloutRecord

_Request = TypeVar("_Request")
_Prediction = TypeVar("_Prediction")


def _advance(advance, *args):
    try:
        return False, advance(*args)
    except StopIteration as completed:
        return True, completed.value


def collect_batched_rollouts(
    cases: Iterable[RolloutCase],
    run_episode: Callable[[RolloutCase], Generator[_Request, _Prediction, RolloutRecord]],
    predict_batch: Callable[[Sequence[_Request]], Iterable[_Prediction]],
    *,
    batch_size: int,
) -> tuple[RolloutRecord, ...]:
    """Run independent episodes on worker threads and infer on the caller's thread.

    Each episode generator yields a policy request, receives its prediction,
    and returns its rollout record. It stays on a single worker, including
    cleanup. Adapters own their simulator and RNG state. Each inference batch
    must return predictions in request order. Records are returned in case order.
    """
    cases = tuple(cases)
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("rollout batch size must be a positive integer")
    if len({case.episode_id for case in cases}) != len(cases):
        raise ValueError("batched rollouts require unique episode IDs")

    def drive(case):
        return (yield from run_episode(case))

    results = {}
    for group in batched(cases, batch_size):
        with ExitStack() as resources:
            pending = []
            for case in group:
                worker = resources.enter_context(ThreadPoolExecutor(max_workers=1))
                episode = drive(case)
                resources.callback(lambda w=worker, ep=episode: w.submit(ep.close).result())
                pending.append((case, worker, episode, worker.submit(_advance, episode.__next__)))
            while pending:
                ready, requests = [], []
                for case, worker, episode, future in pending:
                    complete, value = future.result()
                    if complete:
                        if not isinstance(value, RolloutRecord) or value.case != case:
                            raise ValueError(f"rollout worker returned a different case for {case.episode_id}")
                        results[case.episode_id] = value
                    else:
                        ready.append((case, worker, episode))
                        requests.append(value)
                if not ready:
                    break
                predictions = tuple(predict_batch(requests))
                if len(predictions) != len(ready):
                    raise ValueError("batch inference must return one prediction per request")
                pending = [(case, worker, episode, worker.submit(_advance, episode.send, prediction))
                           for (case, worker, episode), prediction in zip(ready, predictions)]
    return tuple(results[case.episode_id] for case in cases)
