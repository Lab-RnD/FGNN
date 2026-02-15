import os

DATA_PATH = './Criteo/'
SOURCE_DATA = './Criteo/dac/train.txt'

os.makedirs(DATA_PATH, exist_ok=True)

train_path = SOURCE_DATA

# ---------- FIRST PASS (Build dictionary) ----------

dic = [dict() for _ in range(39)]
index_count = [1] * 26  # for 26 categorical fields

cnt_train = 0

print("Building Dictionary...")

with open(train_path, 'r') as f:
    for line in f:
        cnt_train += 1

        if cnt_train % 100000 == 0:
            print(f"  - Entry: {cnt_train}")

        split = line.rstrip('\n').split('\t')

        for i in range(13, 39):
            val = split[i + 1]
            d = dic[i]

            if val not in d:
                d[val] = [1, 0]

            item = d[val]
            item[1] += 1

            if item[0] == 1 and item[1] > 10:
                index_count[i - 13] += 1
                item[0] = index_count[i - 13]

print(f"Total Entries: {cnt_train}")

# ---------- Build offset (kinds) ----------
kinds = [13]
for i in range(26):
    kinds.append(index_count[i])

for i in range(1, len(kinds)):
    kinds[i] += kinds[i - 1]

print("Dimensions:", len(kinds) - 1)
print("Offsets:", kinds)

# ---------- SECOND PASS (Generate dataset) ----------

f_train_value = open(os.path.join(DATA_PATH, 'train_x.txt'), 'w')
f_train_index = open(os.path.join(DATA_PATH, 'train_i.txt'), 'w')
f_train_label = open(os.path.join(DATA_PATH, 'train_y.txt'), 'w')

BUFFER_SIZE = 50000
buf_x, buf_i, buf_y = [], [], []

print("Format Training Data...")

cnt_train = 0

with open(train_path, 'r') as f:
    for line in f:
        cnt_train += 1

        if cnt_train % 100000 == 0:
            print(f"  > Entry: {cnt_train}")

        split = line.rstrip('\n').split('\t')

        label = split[0]

        entry = ['0'] * 39
        index = [0] * 39

        # Numerical features (1-13)
        for i in range(13):
            val = split[i + 1]
            if val:
                entry[i] = val
            index[i] = i + 1

        # Categorical features (14-39)
        for j in range(26):
            col = 13 + j
            val = split[col + 1]

            if val:
                entry[col] = '1'

            idx = dic[col][val][0]
            index[col] = idx + kinds[j]

        buf_x.append(' '.join(entry))
        buf_i.append(' '.join(map(str, index)))
        buf_y.append(label)

        # ---- Batch write (big performance gain) ----
        if len(buf_x) >= BUFFER_SIZE:
            f_train_value.write('\n'.join(buf_x) + '\n')
            f_train_index.write('\n'.join(buf_i) + '\n')
            f_train_label.write('\n'.join(buf_y) + '\n')
            buf_x.clear()
            buf_i.clear()
            buf_y.clear()

# Flush remaining
if buf_x:
    f_train_value.write('\n'.join(buf_x) + '\n')
    f_train_index.write('\n'.join(buf_i) + '\n')
    f_train_label.write('\n'.join(buf_y) + '\n')

f_train_value.close()
f_train_index.close()
f_train_label.close()

print("Finished.")
