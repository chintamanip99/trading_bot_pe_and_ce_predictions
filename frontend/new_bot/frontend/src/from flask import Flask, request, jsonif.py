from flask import Flask, request, jsonify

app = Flask(__name__)

# Example: In-memory "database"
referrals = []

@app.route('/refer', methods=['GET', 'POST'])
def refer():
    if request.method == 'POST':
        data = request.get_json()
       


if __name__ == '__main__':
    app.run(debug=True)
