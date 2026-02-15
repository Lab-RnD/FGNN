# FGNN

### Format Input Data
The input data must be organized in the following structure:
* train_x: A matrix of shape (num_sample, num_field). train_x[s][t] represents the value of field t for sample s. For categorical features, the default value is 1.
* train_i: A matrix of shape (num_sample, num_field). train_i[s][t] represents the feature index of field t for sample s. The maximum value in train_i corresponds to the total feature size.
* train_y: A vector containing the label for each sample in the dataset- .

For details on how to preprocess the raw data into this format, refer to data/Criteo/prep.py.

### Prequisites
The below commands are the required library
```
python -m pip install --upgrade pip
python -m pip install numpy
python -m pip install pandas
python -m pip install tensorflow
python -m pip install scikit-learn
```

### Example
The Avazu and Criteo are very large datasets, those datasets must be processed before being used.

Example: Using Criteo dataset
```
cd data
mkdir Criteo
python ./Criteo/prep.py
python ./skfold.py
python ./Criteo/scale.py

cd ../
$env:CUDA_VISIBLE_DEVICES="0"
python /Source/FGNN/code/train.py --data_path data --data Criteo --blocks 3 --heads 2 --block_shape "[64,64,64]" --is_save --has_residual --save_path ./models/Criteo/fgnn_64x64x64/ --field_size 39 --run_times 1 --epoch 3 --batch_size 1024

```