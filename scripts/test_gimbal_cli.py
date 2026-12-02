"""Exercise CLI guards and shutdown without opening any CAN interface."""
import argparse,json,os,subprocess,tempfile,unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BIN=Path(os.environ.get('CVPROJ_GIMBAL_BIN',ROOT/'build-gimbal/cpp/cvproj_gimbal'))


class GimbalCliTests(unittest.TestCase):
    def run_cli(self,*args,input=''):
        return subprocess.run([str(BIN),*map(str,args)],input=input,text=True,capture_output=True,timeout=5)

    def test_pending_hardware_is_reported_without_opening_can(self):
        result=self.run_cli('--config',ROOT/'configs/face_gimbal_hardware.example.conf','--validate-config')
        self.assertEqual(result.returncode,2,result.stderr)
        value=json.loads(result.stdout)
        self.assertFalse(value['hardware_ready'])
        self.assertFalse(value['hardware_output'])
        self.assertIn('yaw-id',value['missing'])
        self.assertIn('pitch-id',value['missing'])

    def test_real_mode_needs_both_flags_and_measured_calibration(self):
        for args in [('--real',),('--enable-motion',),('--real','--enable-motion')]:
            result=self.run_cli(*args)
            self.assertNotEqual(result.returncode,0,args)

    def test_default_eof_produces_zero_virtual_output(self):
        result=self.run_cli()
        self.assertEqual(result.returncode,0,result.stderr)
        values=[json.loads(line) for line in result.stdout.splitlines()]
        self.assertTrue(values[-1]['final'])
        self.assertFalse(any(v['hardware_output'] for v in values))
        self.assertEqual(values[-1]['yaw_deg_s'],0)
        self.assertEqual(values[-1]['pitch_deg_s'],0)

    def test_malformed_input_fails_instead_of_becoming_a_target(self):
        result=self.run_cli(input='demo malformed packet\n')
        self.assertNotEqual(result.returncode,0)

    def test_configuration_cannot_enable_hardware_by_itself(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'config.conf'
            path.write_text('mode=real\ncalibration-verified=false\n',encoding='utf-8')
            result=self.run_cli('--config',path)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertFalse(any(json.loads(line)['hardware_output'] for line in result.stdout.splitlines()))

    def test_validation_of_complete_sample_does_not_open_devices(self):
        values={'calibration-verified':'true','axes-mapping-verified':'true',
                'hardware-watchdog-confirmed':'true','hardware-watchdog-timeout-ms':'100',
                'can-interface':'NO_CAN_DEVICE'}
        for axis,node,direction in [('yaw',1,1),('pitch',2,-1)]:
            values.update({axis+'-id':hex(0x8000|node),axis+'-feedback-id':hex(node<<8),
                axis+'-direction':str(direction),axis+'-feedback-zero-deg':'0',
                axis+'-min-position-deg':'-10',axis+'-max-position-deg':'10',
                axis+'-axis-deg-per-motor-rev':'360'})
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'config.conf'
            path.write_text(''.join(f'{key}={value}\n' for key,value in values.items()),encoding='utf-8')
            result=self.run_cli('--config',path,'--validate-config')
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertTrue(json.loads(result.stdout)['hardware_ready'])
            self.assertFalse(json.loads(result.stdout)['hardware_output'])
            values['pitch-id']=values['yaw-id']
            path.write_text(''.join(f'{key}={value}\n' for key,value in values.items()),encoding='utf-8')
            result=self.run_cli('--config',path,'--validate-config')
            self.assertEqual(result.returncode,2,result.stderr)
            self.assertFalse(json.loads(result.stdout)['hardware_ready'])

    def test_virtual_camera_has_explicit_simulation_labels(self):
        result=self.run_cli('--simulate','--seconds','.15')
        self.assertEqual(result.returncode,0,result.stderr)
        values=[json.loads(line) for line in result.stdout.splitlines()]
        self.assertGreater(len(values),1)
        self.assertTrue(all(v['closed_loop_simulation'] and not v['hardware_output'] for v in values))
        self.assertTrue(all(v['source']=='demo' for v in values))
        self.assertEqual(values[-1]['yaw_deg_s'],0)
        self.assertEqual(values[-1]['pitch_deg_s'],0)


if __name__=='__main__':
    unittest.main(verbosity=2)
