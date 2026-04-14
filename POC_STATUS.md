# ByteSim to M4 Training Pipeline - POC Status

## Overview

Successfully completed the POC to prove the ByteSim → M4 training pipeline works end-to-end.

## Training Results

| Epoch | Train Loss |
|-------|------------|
| 0     | 1.120      |
| 1     | 0.851      |
| 2     | 0.648      |

**Conclusion**: Pipeline is functional. Loss decreased over 3 epochs, demonstrating the training loop works correctly.

## Files Created/Modified

### Created Files

| File | Location | Description |
|------|----------|-------------|
| `bytesim2m4.py` | `util/bytesim2m4.py` | Converter script: ByteSim FCT log → M4 training format |
| `poc_config.yaml` | `config/poc_config.yaml` | POC training configuration |
| `run_poc.sh` | `util/run_poc.sh` | Execution shell script |

### Modified Files

| File | Changes |
|------|---------|
| `main_train.py` | Added CPU training support: `accelerator="cpu"` with `devices=1` when `gpu: []` |
| `util/model.py` | 1. Changed `n_links` from 96 to 256<br>2. Changed LR scheduler monitor from `val_loss` to `train_loss_epoch` |
| `util/dataset.py` | Changed `n_links` from 96 to 256 |

## Key Discoveries

1. **M4 Training Data Format**:
   - `flow_to_path.npy`: Must be object array where each element is a list of link ID strings
   - `flink.npy`: Fixed-width string array (e.g., `<U16`), not object array
   - `n_links`: Hardcoded in model/dataset, must match topology link count

2. **CPU Training**:
   - PyTorch Lightning requires `accelerator="cpu"` with `devices=1` (not `devices=[]`)
   - No GPU available on devbox

3. **Single Busy Period**:
   - 80 flows generated 1 busy period
   - Set `train_frac: 1.0` to use all data for training
   - LR scheduler needs to monitor `train_loss_epoch` instead of `val_loss`

## Data Flow

```
ByteSim (main_torxs1_test)
    ↓
FCT Log (test_nic_fct.log)
    ↓
bytesim2m4.py converter
    ↓
M4 Training Data (.npy files)
    ↓
M4 Training (main_train.py)
    ↓
Trained Model
```

## Generated Data

- **ByteSim FCT log**: `~/wk/bytesim/log/m4_poc/test_nic_fct.log` (80 flows)
- **M4 Training data**: `~/wk/m4/converted_data/0/ns3/`
  - 80 flows, 19 nodes, 256 links, 1 busy period
  - FCT range: 9.1ms - 86.6ms

## Next Steps (Future Work)

1. Generate more ByteSim data for proper training (multiple busy periods)
2. Restore `train_frac: 0.9` for train/val split
3. Restore `val_loss` monitoring when validation data available
4. Parameterize `n_links` instead of hardcoding
5. Run on GPU machine for faster training
6. Evaluate model accuracy on test data

## Commands Reference

### Run Converter
```bash
cd ~/wk/m4 && source .venv/bin/activate
python util/bytesim2m4.py \
    --fct_log ~/wk/bytesim/log/m4_poc/test_nic_fct.log \
    --topology ~/wk/bytesim/topo_files/clos128_8gpu_4nic.json \
    --output_dir converted_data/0/ns3 \
    --msg_size 100000
```

### Run Training
```bash
cd ~/wk/m4 && source .venv/bin/activate
python main_train.py \
    --mode=train \
    --train_config=./config/poc_config.yaml \
    --dir_input=./converted_data \
    --dir_output=./poc_results \
    --note poc_bytesim
```
