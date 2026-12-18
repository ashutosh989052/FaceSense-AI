const path = require("path");
const HtmlWebpackPlugin = require("html-webpack-plugin");

module.exports = {
    entry: "./src/index.jsx",

    output: {
        path: path.resolve(__dirname, "dist"),
        filename: "bundle.js",
        clean: true,
        publicPath: "/"
    },

    resolve: {
        extensions: [".js", ".jsx"]
    },

    module: {
        rules: [
            {
                test: /\.jsx?$/,
                exclude: /node_modules/,
                use: {
                    loader: "babel-loader"
                }
            },
            {
                test: /\.css$/,
                use: ["style-loader", "css-loader"]
            }
        ]
    },

    plugins: [
        new HtmlWebpackPlugin({
            template: "./public/index.html"
        })
    ],

    devServer: {
        static: {
            directory: path.join(__dirname, "public")
        },
        port: 3000,
        open: true,
        hot: true,
        historyApiFallback: true
    },
    devServer: {
    host: "0.0.0.0",
    static: {
        directory: path.join(__dirname, "public")
    },
    port: 3000,
    open: true,
    hot: true,
    historyApiFallback: true
},

    devtool: "source-map"
};