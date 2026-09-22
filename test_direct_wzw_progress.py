"""Offline lifecycle tests; the production relay is never contacted here."""
from concurrent.futures import ThreadPoolExecutor
import io
import os
import unittest
from unittest.mock import patch
import warnings

from progressrelay import Reporter as RealReporter
import direct_wzw_progress as progress_module


class ProgressTests(unittest.TestCase):
    def setUp(self):
        self.reporters=[]
        self.stream=io.StringIO()
        self.env=patch.dict(os.environ,{'PROGRESS_RELAY_URL':'ws://127.0.0.1:8765/ws/producer',
                                       'PROGRESS_RELAY_PRODUCER_TOKEN':'offline-placeholder'},clear=True)
        self.env.start();self.addCleanup(self.env.stop)
        self.no_start=patch.object(RealReporter,'start',side_effect=AssertionError('offline test started a network sender'))
        self.no_start.start();self.addCleanup(self.no_start.stop)
        def factory(**kwargs):
            reporter=RealReporter(autostart=False,**kwargs)
            self.reporters.append(reporter)
            return reporter
        self.factory=patch.object(progress_module,'Reporter',side_effect=factory)
        self.factory.start();self.addCleanup(self.factory.stop)

    def run_progress(self,**kwargs):
        return progress_module.progress_run('Offline lifecycle test',stream=self.stream,**kwargs)

    def test_one_reporter_known_unknown_totals_and_local_display(self):
        with self.run_progress() as run:
            with run.task('Known cases',total=3,unit='cases') as known:
                for _ in range(3):known.advance()
            with run.task('Unknown evaluations',total=None,unit='evaluations') as unknown:
                unknown.advance(2)
        self.assertEqual(len(self.reporters),1)
        self.assertEqual(run.session_status,'completed')
        self.assertTrue(run.flush_ok)
        values=run.snapshot()
        self.assertEqual(values[known.id]['completed'],3)
        self.assertEqual(values[known.id]['total'],3)
        self.assertEqual(values[unknown.id]['completed'],2)
        self.assertIsNone(values[unknown.id]['total'])
        self.assertEqual(known.status,'completed')
        self.assertEqual(unknown.status,'completed')
        self.assertIn('Known cases',self.stream.getvalue())
        self.assertIn('3/3',self.stream.getvalue())

    def test_changing_totals_parent_and_explicit_cancellation(self):
        with self.run_progress(local=False) as run:
            with run.task('Phase',total=1,unit='phases') as parent:
                with run.task('Adaptive work',total=None,unit='evaluations',parent_id=parent) as child:
                    child.advance()
                    child.update(total=3,completed=2,description='Refined work')
                    child.cancel()
                parent.advance()
        state=run.snapshot()[child.id]
        self.assertEqual(state['parent_id'],parent.id)
        self.assertEqual(state['completed'],2)
        self.assertEqual(state['status'],'cancelled')
        self.assertEqual(state['total'],3)
        self.assertEqual(run.session_status,'completed')

    def test_worker_exception_observed_by_future_fails_task_and_session(self):
        def worker(run):
            with run.task('Worker',total=2,unit='records') as task:
                task.advance()
                raise LookupError('intentional offline worker failure')
        with self.assertRaises(LookupError):
            with self.run_progress(local=False) as run:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    pool.submit(worker,run).result()
        self.assertEqual(run.session_status,'failed')
        state=next(iter(run.snapshot().values()))
        self.assertEqual(state['status'],'failed')
        self.assertEqual(state['completed'],1)

    def test_keyboard_interrupt_cancels_active_task_and_run(self):
        with self.assertRaises(KeyboardInterrupt):
            with self.run_progress(local=False) as run:
                with run.task('Interruptible work',total=None) as task:
                    task.advance()
                    raise KeyboardInterrupt
        self.assertEqual(task.status,'cancelled')
        self.assertEqual(run.session_status,'cancelled')
        self.assertTrue(run.flush_ok)

    def test_abandoned_task_is_cancelled_and_close_is_idempotent(self):
        with self.run_progress(local=False) as run:
            task=run.task('Unfinished work',total=4)
            task.advance()
        self.assertEqual(task.status,'cancelled')
        self.assertEqual(run.session_status,'cancelled')
        self.assertTrue(run.close())
        with self.assertRaises(RuntimeError):task.advance()

    def test_missing_configuration_fails_before_any_reporter_is_created(self):
        with patch.dict(os.environ,{},clear=True):
            with self.assertRaises(progress_module.ProgressConfigurationError):
                with self.run_progress():self.fail('missing credentials silently ignored')
        self.assertEqual(self.reporters,[])

    def test_ordinary_run_does_not_wait_and_required_gate_uses_ten_seconds(self):
        with patch.object(RealReporter,'wait_connected',return_value=False) as wait:
            with self.run_progress(local=False):pass
            wait.assert_not_called()
            with self.assertRaises(progress_module.ProgressUnavailable):
                with self.run_progress(local=False,require_connected=True) as run:pass
            wait.assert_called_once_with(timeout=10)

    def test_connection_gate_interrupt_closes_cancelled(self):
        run=self.run_progress(local=False,require_connected=True)
        with patch.object(RealReporter,'wait_connected',side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                with run:pass
        self.assertEqual(run.session_status,'cancelled')
        self.assertTrue(run.flush_ok)

    def test_initialization_and_flush_errors_do_not_expose_details(self):
        marker='private-synthetic-value'
        with patch.object(progress_module,'Reporter',side_effect=ValueError(marker)):
            with self.assertRaises(progress_module.ProgressConfigurationError) as error:
                with self.run_progress():pass
        self.assertNotIn(marker,str(error.exception))
        with patch.object(RealReporter,'close',side_effect=RuntimeError(marker)):
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter('always')
                with self.run_progress(local=False) as run:pass
        self.assertFalse(run.flush_ok)
        self.assertTrue(captured)
        self.assertNotIn(marker,str(captured[-1].message))

    def test_adaptive_shutdown_covers_terminal_burst_and_is_bounded(self):
        with patch.object(RealReporter,'close',return_value=True) as close:
            with self.run_progress(local=False) as run:
                for i in range(240):
                    with run.task('Synthetic phase',total=1) as task:task.advance()
            self.assertAlmostEqual(run.shutdown_timeout_used,20.4)
            close.assert_called_once_with(timeout=run.shutdown_timeout_used,status='completed')
        with patch.object(RealReporter,'close',return_value=True):
            with self.run_progress(local=False,close_timeout=3) as run:pass
            self.assertEqual(run.shutdown_timeout_used,3)
        with self.assertRaises(ValueError):self.run_progress(close_timeout=56)

    def test_invalid_counts_and_totals_are_rejected(self):
        with self.run_progress(local=False) as run:
            with self.assertRaises(ValueError):run.task('Empty known total',total=0)
            with run.task('Valid unknown total',total=None) as task:
                with self.assertRaises(ValueError):task.advance(-1)
                with self.assertRaises(ValueError):task.update(total=0)
                self.assertEqual(task.completed,0)


if __name__=='__main__':
    unittest.main()
