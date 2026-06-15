# ==============================================构建特征提取模型============================================================
# encoder

n_inputs = 1000
input_layer = Input(shape=(n_inputs,))  # 定义输入维度

e1 = Dense(n_inputs/2, activation="relu")(input_layer)
e2 = Dense(n_inputs/8, activation="relu")(e1)

# 瓶颈层
encoded = Dense(5, activation="relu")(e2)

# decoder
d2 = Dense(n_inputs/8, activation="sigmoid")(encoded)
decoded = Dense(n_inputs/2, activation="sigmoid")(d2)
output = Dense(n_inputs, activation='linear')(decoded)

# 使用Model进行合并为自编码器
autoencoder = Model(input_layer, output)

# 定义encoder 模型
encoder = Model(input_layer, encoded)

# 编译模型
autoencoder.compile(loss="mse", optimizer='adam', metrics=["accuracy"])

# 训练模型
autoencoder.fit(features_train, features_train, validation_data=(features_test, features_test), epochs=50, batch_size=256, shuffle=True, verbose=2)

# 提取训练集特征
encoded_train = encoder.predict(features_train)
# 提取测试集特征
encoded_test = encoder.predict(features_test)

# 归一化特征
scaler = MinMaxScaler()
normalized_features_test = scaler.fit_transform(encoded_test)
normalized_features_train = scaler.fit_transform(encoded_train)