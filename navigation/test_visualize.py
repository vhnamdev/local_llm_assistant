import json
from pathlib import Path
import tempfile
import unittest

from .visualize import load_replay,make_figure


class ReplayTests(unittest.TestCase):
    def test_actual_rust_report_renders_initial_motion_and_final_state(self):
        directory=Path(__file__).parent/'runs/slm_rust_navigation_v1/cli_forward'
        replay=load_replay(directory)
        self.assertEqual(replay['frames'][0]['state'],replay['result']['initial_state'])
        self.assertEqual(replay['frames'][-1]['state'],replay['result']['final_state'])
        self.assertEqual(replay['frames'][-1]['task']['status'],'complete')
        fig,draw=make_figure(replay)
        for i in (0,len(replay['frames'])//2,len(replay['frames'])-1):draw(i)
        with tempfile.TemporaryDirectory() as directory:
            png=Path(directory)/'frame.png';fig.savefig(png)
            self.assertGreater(png.stat().st_size,1000)
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_invalid_trace_fails_instead_of_showing_fabricated_motion(self):
        with tempfile.TemporaryDirectory() as directory:
            directory=Path(directory)
            source=Path(__file__).parent/'runs/slm_rust_navigation_v1/cli_forward'
            for name in ('manifest.json','result.json'):
                (directory/name).write_text((source/name).read_text())
            (directory/'trace.jsonl').write_text(json.dumps({'state':[float('nan')]*6,'time_s':.1})+'\n')
            with self.assertRaisesRegex(ValueError,'Invalid recorded poses'):load_replay(directory)


if __name__=='__main__':unittest.main()
