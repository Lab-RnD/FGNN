import os

train_path = './train.csv'
output_dir = './Avazu'

os.makedirs(output_dir, exist_ok=True)

f_train_value = open(os.path.join(output_dir, 'train_x.txt'), 'w')
f_train_index = open(os.path.join(output_dir, 'train_i.txt'), 'w')
f_train_label = open(os.path.join(output_dir, 'train_y.txt'), 'w')

debug = False
tune = False

Column = 24
label_index = 1
Bound = [5] * Column

# Feature configuration
numerical = [0] * Column
numerical[label_index] = -1  # exclude label

numr_feat = []  # if needed later

cate_feat = [i for i in range(Column) if numerical[i] == 0]

# Precompute index offsets
index_others = [0] * Column
index_cnt = 0

for i in numr_feat:
    index_others[i] = index_cnt
    numerical[i] = 1
    index_cnt += 1

for i in cate_feat:
    index_others[i] = index_cnt
    index_cnt += 1

# Dictionary storage
dic = [dict() for _ in range(Column)]

print("Building Features...")

write_buffer_i = []
write_buffer_x = []
write_buffer_y = []

BUFFER_SIZE = 50000

with open(train_path, 'r') as f1:
    next(f1)  # skip header

    for cnt_line, line in enumerate(f1, start=1):

        if cnt_line % 1000000 == 0:
            print(f"  > line [{cnt_line}], index [{index_cnt}]")

        if debug and cnt_line >= 10000:
            break

        split = line.rstrip('\n').split(',')

        # ---------- Update dictionary ----------
        for i in cate_feat:
            val = split[i]
            if not val:
                continue

            d = dic[i]
            if val not in d:
                d[val] = [index_others[i], 0]

            d[val][1] += 1

            if d[val][0] == index_others[i] and d[val][1] == Bound[i]:
                d[val][0] = index_cnt
                index_cnt += 1

        # ---------- Generate training data ----------
        if not tune:
            label = '1' if split[label_index] != '0' else '0'

            index = []
            value = []

            for i in range(Column):
                if i == label_index:
                    continue

                val = split[i]

                if numerical[i] == 1:
                    index.append(index_others[i])
                    value.append(val if val else '0')
                else:
                    if val:
                        index.append(dic[i][val][0])
                        value.append('1')
                    else:
                        index.append(index_others[i])
                        value.append('0')

            write_buffer_i.append(' '.join(map(str, index)))
            write_buffer_x.append(' '.join(value))
            write_buffer_y.append(label)

            # ---------- Batch write ----------
            if len(write_buffer_i) >= BUFFER_SIZE:
                f_train_index.write('\n'.join(write_buffer_i) + '\n')
                f_train_value.write('\n'.join(write_buffer_x) + '\n')
                f_train_label.write('\n'.join(write_buffer_y) + '\n')

                write_buffer_i.clear()
                write_buffer_x.clear()
                write_buffer_y.clear()

# Flush remaining
if write_buffer_i:
    f_train_index.write('\n'.join(write_buffer_i) + '\n')
    f_train_value.write('\n'.join(write_buffer_x) + '\n')
    f_train_label.write('\n'.join(write_buffer_y) + '\n')

f_train_index.close()
f_train_value.close()
f_train_label.close()

print(f"Finished index_cnt [{index_cnt}]")
