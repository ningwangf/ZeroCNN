import os, sys
sys.path.insert(0, os.getcwd())
import tensorflow as tf
from tools.methods2to7_comparison import load_notebook_runtime, make_method_loss

os.environ.setdefault('MPLCONFIGDIR', os.path.abspath('.matplotlib'))
os.environ.setdefault('IPYTHONDIR', os.path.abspath('.ipython'))
os.makedirs(os.environ['MPLCONFIGDIR'], exist_ok=True)
os.makedirs(os.environ['IPYTHONDIR'], exist_ok=True)

ns = load_notebook_runtime('Zero CNN.ipynb')
loss_l0 = ns['custom_loss_function']
loss_la = make_method_loss(ns, 2)

model_output = tf.cast(ns['Ground_truth'], tf.float32)
gt = tf.cast(ns['Ground_truth'], tf.float32)

v0 = float(loss_l0(gt, model_output).numpy())
v2 = float(loss_la(gt, model_output).numpy())
print('L0:', v0, flush=True)
print('La(method2):', v2, flush=True)
print('abs diff:', abs(v0-v2), flush=True)

model_output2 = tf.cast(ns['Ground_truth'], tf.float32) + 0.01*tf.random.normal(tf.shape(ns['Ground_truth']), seed=42)
v0b = float(loss_l0(gt, model_output2).numpy())
v2b = float(loss_la(gt, model_output2).numpy())
print('L0 perturbed:', v0b, flush=True)
print('La perturbed:', v2b, flush=True)
print('abs diff perturbed:', abs(v0b-v2b), flush=True)
