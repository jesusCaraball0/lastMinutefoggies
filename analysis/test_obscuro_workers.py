"""Small concurrent publication/deadline checks on an actual native chess tree."""
from fractions import Fraction
import threading
import time
import unittest

from analysis.obscuro_chess_game import ExactBelief, _infoset
from analysis.obscuro_growing import ChessExpander, NativeGrowingSearch
from analysis.obscuro_kluss import HistoryForest, HistoryNode
from analysis.obscuro_partial import PartialBlueprint, evaluate_partial
from analysis.obscuro_reuse import freeze_blueprint
from analysis.obscuro_workers import GrowingWorkers, GrowingWorkerError


def native_tree(max_nodes=2000):
    belief=ExactBelief.initial(True)
    h=belief.histories[0]
    n=HistoryNode(h.history,h.fen,tuple(_infoset(p,h.private[p]) for p in (0,1)),'leaf',value_us=0)
    snap=freeze_blueprint(HistoryForest((n,)),{h.history:1},{},{h.history:h.private},version='workers',objective='chess')
    return NativeGrowingSearch(PartialBlueprint(snap,{h.history:0}),
        expander=ChessExpander({h.history:h},lambda b,c:0,True),plain=True,max_nodes=max_nodes)


class SlowEvaluator:
    created=[]
    delay=.01
    def __init__(self):
        self.closed=False
        self.calls=0
        self.thread=None
        self.created.append(self)
    def __call__(self,b,c):return Fraction(0)
    def children(self,b,c):
        from referee import fow_moves
        self.thread=threading.get_ident()
        self.calls+=1
        time.sleep(self.delay)
        return {m.uci():Fraction(0) for m in fow_moves(b)}
    def close(self):self.closed=True
    def identity(self):return dict(calls=self.calls,thread=self.thread)


class WorkerTests(unittest.TestCase):
    def setUp(self):
        SlowEvaluator.created=[]

    def solve(self,native,workers,until):
        count=0
        while time.monotonic()<until:
            with workers.lock:
                native.step()
                count+=1
            workers.notify_solver()
            time.sleep(.001)
        return count

    def test_evaluation_releases_fifo_lock_and_publication_is_complete(self):
        native=native_tree()
        native.step()  # mark the root visited, before creating expanders
        deadline=time.monotonic()+.16
        with GrowingWorkers(native,SlowEvaluator,True,deadline=deadline) as workers:
            count=self.solve(native,workers,workers.expand_until)
            workers.stop_and_join()
            with workers.lock:
                final=native.step()
                snap=native.snapshot()
        self.assertGreater(count,2)  # solver ran during the .01s outside-lock query
        self.assertGreater(workers.status['publications'],0)
        self.assertEqual(workers.status['inflight'],0)
        self.assertFalse(workers.status['errors'])
        self.assertEqual(len(SlowEvaluator.created),2)
        self.assertTrue(all(e.closed for e in SlowEvaluator.created))
        self.assertEqual(len({id(e) for e in SlowEvaluator.created}),2)
        self.assertTrue(all(e.thread!=threading.get_ident() for e in SlowEvaluator.created if e.calls))
        self.assertEqual(len(native.nodes),len(native.node_ids))
        self.assertEqual(len(set(native.node_ids.values())),len(native.node_ids))
        evaluate_partial(snap)
        current=final.policy[(0,snap.snapshot.forest.by_id()['start'].infosets[0])]
        self.assertEqual(set(current),{e.action for e in snap.snapshot.forest.by_id()['start'].edges})
        self.assertEqual(sum(current.values()),1)

    def test_duplicate_inflight_root_is_evaluated_once_and_published_once(self):
        native=native_tree()
        native.step()
        class RootOnly:
            delay=.025
            def __call__(self,b,c):return Fraction(0)
            def children(self,b,c):
                from referee import fow_moves
                time.sleep(self.delay)
                return {m.uci():0 for m in fow_moves(b)}
        deadline=time.monotonic()+.09
        # With no solver while evaluating, every child remains New after root
        # publication, so neither worker can descend and expand it again.
        with GrowingWorkers(native,RootOnly,True,deadline=deadline) as workers:
            time.sleep(.055)
            status=workers.stop_and_join()
        self.assertEqual(status['publications'],1)
        self.assertEqual(native.nodecount,21)
        self.assertGreater(status['duplicates'],0)
        self.assertEqual(status['inflight'],0)

    def test_stop_joins_inflight_complete_work_and_reports_overrun(self):
        native=native_tree();native.step()
        entered=threading.Event()
        release=threading.Event()
        class Blocked(SlowEvaluator):
            def children(self,b,c):
                from referee import fow_moves
                entered.set()
                release.wait(1)
                return {m.uci():0 for m in fow_moves(b)}
        deadline=time.monotonic()+.03
        workers=GrowingWorkers(native,Blocked,True,deadline=deadline)
        workers.__enter__()
        self.assertTrue(entered.wait(.5))
        time.sleep(.04)
        release.set()
        status=workers.stop_and_join()
        self.assertGreaterEqual(status['late_publications'],1)
        self.assertGreater(status['deadline_overrun_seconds'],0)
        self.assertEqual(status['inflight'],0)
        self.assertEqual(native.nodecount,21)
        native.step()  # final fixed-tree solve is possible after join
        self.assertEqual(workers.stop_and_join()['publications'],status['publications'])

    def test_node_cap_stops_workers_without_partial_publication(self):
        native=native_tree(max_nodes=10);native.step()
        with GrowingWorkers(native,SlowEvaluator,True,deadline=time.monotonic()+.1) as workers:
            time.sleep(.035)
            status=workers.stop_and_join()
        self.assertTrue(status['node_limit'])
        self.assertEqual(native.nodecount,1)
        self.assertEqual(status['publications'],0)
        self.assertEqual(set(native.records),{'start'})

    def test_worker_error_is_raised_once_and_evaluator_closed(self):
        native=native_tree();native.step()
        class Broken(SlowEvaluator):
            def children(self,b,c):raise RuntimeError('test evaluator failure')
        workers=GrowingWorkers(native,Broken,True,deadline=time.monotonic()+.1)
        workers.__enter__()
        time.sleep(.02)
        with self.assertRaisesRegex(GrowingWorkerError,'test evaluator failure'):
            workers.stop_and_join()
        self.assertTrue(workers.stop_and_join()['errors'])
        workers.__exit__(None,None,None)  # no repeated exception during cleanup
        self.assertTrue(all(e.closed for e in SlowEvaluator.created))

    def test_expanders_stop_before_refinement_window(self):
        native=native_tree();native.step()
        deadline=time.monotonic()+.14
        with GrowingWorkers(native,SlowEvaluator,True,deadline=deadline,refine_fraction=.5) as workers:
            self.solve(native,workers,workers.expand_until)
            workers.stop_and_join()
            published=workers.status['publications']
            with workers.lock:
                revision=native.revision
            self.solve(native,workers,deadline)
            self.assertEqual(native.revision,revision)
        self.assertEqual(workers.status['publications'],published)


if __name__=='__main__':unittest.main()


class SolverOwnedWorkerTests(unittest.TestCase):
    """The solver thread owns the tree: it selects and publishes; expanders only evaluate."""
    def setUp(self):
        SlowEvaluator.created=[]

    def solve(self,native,workers,until):
        count=0
        while time.monotonic()<until:
            native.step()
            count+=1
            workers.notify_solver()
            time.sleep(.001)
        return count

    def test_publications_happen_on_the_solver_thread_and_are_complete(self):
        native=native_tree();native.step()
        published=[]
        original=native.publish_expansion
        def record(history,expansion):
            published.append(threading.get_ident())
            return original(history,expansion)
        native.publish_expansion=record
        deadline=time.monotonic()+.2
        with GrowingWorkers(native,SlowEvaluator,True,deadline=deadline,solver_owned=True) as workers:
            count=self.solve(native,workers,workers.expand_until)
            status=workers.stop_and_join()
        self.assertGreater(count,2)
        self.assertGreater(status['publications'],1)
        self.assertEqual(set(published),{threading.get_ident()})
        self.assertEqual(status['inflight'],0)
        self.assertFalse(status['errors'])
        self.assertTrue(all(e.closed for e in SlowEvaluator.created))
        self.assertTrue(all(e.thread!=threading.get_ident() for e in SlowEvaluator.created if e.calls))
        self.assertEqual(len(native.nodes),len(native.node_ids))
        snap=native.snapshot()
        evaluate_partial(snap)

    def test_finished_work_is_published_at_join(self):
        native=native_tree();native.step()
        deadline=time.monotonic()+.5
        workers=GrowingWorkers(native,SlowEvaluator,True,deadline=deadline,solver_owned=True)
        workers.__enter__()
        workers.notify_solver()   # select the root
        time.sleep(.05)           # evaluated, not yet published
        self.assertEqual(native.nodecount,1)
        status=workers.stop_and_join()
        self.assertEqual(status['publications'],1)
        self.assertEqual(native.nodecount,21)
        self.assertEqual(status['inflight'],0)

    def test_node_cap_and_errors_are_reported(self):
        native=native_tree(max_nodes=10);native.step()
        with GrowingWorkers(native,SlowEvaluator,True,deadline=time.monotonic()+.1,solver_owned=True) as workers:
            self.solve(native,workers,time.monotonic()+.05)
            status=workers.stop_and_join()
        self.assertTrue(status['node_limit'])
        self.assertEqual(native.nodecount,1)
        native=native_tree();native.step()
        class Broken(SlowEvaluator):
            def children(self,b,c):raise RuntimeError('test evaluator failure')
        workers=GrowingWorkers(native,Broken,True,deadline=time.monotonic()+.1,solver_owned=True)
        workers.__enter__()
        self.solve(native,workers,time.monotonic()+.03)
        with self.assertRaisesRegex(GrowingWorkerError,'test evaluator failure'):
            workers.stop_and_join()
        self.assertTrue(all(e.closed for e in SlowEvaluator.created))
