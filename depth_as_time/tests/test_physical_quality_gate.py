import copy
import unittest
from depth_as_time.toy.assess_physical_quality import assess

class PhysicalQualityGateTests(unittest.TestCase):
    def fixture(self):
        maps={'models':[{'tag':coupling,'stage':stage,'queries':[{'s':t,'t':t,'slope_ratio':1.} for t in [.8,.9,.95,.99,1.]],'adjacent_diagonal_condition_changes':[{'fraction_exactly_equal':0.}]*6,'adjacent_actual_bf16_modulation_changes':[{'fraction_exactly_equal':0.}]*6} for coupling in ['joint','product'] for stage in ['flm','fmlm']]}
        components={'cells':[{'tag':coupling,'sigma':.25,'endpoint_moments':{'student':{'mode_orthogonal_trace_ratio':1.}},'fit_summary':{}} for coupling in ['joint','product']]}
        return maps,components
    def test_all_gates_required(self):
        m,c=self.fixture();self.assertTrue(assess(m,c)['strict_predeclared_quality_pass'])
        c['cells'][0]['endpoint_moments']['student']['mode_orthogonal_trace_ratio']=.3
        self.assertFalse(assess(m,c)['strict_predeclared_quality_pass'])
    def test_late_clock_collapse_and_diagonal_underfit_fail(self):
        m,c=self.fixture();m['models'][0]['adjacent_diagonal_condition_changes'][-1]={'fraction_exactly_equal':1.}
        self.assertFalse(assess(m,c)['strict_predeclared_quality_pass'])
        m,c=self.fixture();m['models'][1]['queries'][-1]['slope_ratio']=.7
        self.assertFalse(assess(m,c)['fmlm_map_checks_pass'])

if __name__=='__main__':unittest.main()
