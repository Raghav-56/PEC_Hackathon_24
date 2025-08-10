import React, { useState } from 'react';
import axios from 'axios';

function App() {
  const [file, setFile] = useState(null);
  const [query, setQuery] = useState('');
  const [results, setResults] = useState([]);

  const handleFileChange = (event) => {
    setFile(event.target.files[0]);
  };

  const handleFileUpload = async () => {
    if (!file) {
      alert('Please select a file first!');
      return;
    }

    const formData = new FormData();
    formData.append('file', file);

    try {
      const response = await axios.post('http://localhost:8000/upload', formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      });
      alert(response.data.message);
    } catch (error) {
      console.error('Error uploading file:', error);
      alert('Error uploading file');
    }
  };

  const handleQueryChange = (event) => {
    setQuery(event.target.value);
  };

  const handleQuerySubmit = async () => {
    if (!query) {
      alert('Please enter a query!');
      return;
    }

    try {
      const response = await axios.post('http://localhost:8000/query', { text: query });
      setResults(response.data.results);
    } catch (error) {
      console.error('Error querying:', error);
      alert('Error querying documents');
    }
  };

  return (
    <div className="App">
      <h1>PDF Query System</h1>
      
      <div>
        <input type="file" onChange={handleFileChange} accept=".pdf" />
        <button onClick={handleFileUpload}>Upload PDF</button>
      </div>

      <div>
        <input 
          type="text" 
          value={query} 
          onChange={handleQueryChange} 
          placeholder="Enter your query"
        />
        <button onClick={handleQuerySubmit}>Search</button>
      </div>

      <div>
        <h2>Results:</h2>
        {results.map((result, index) => (
          <div key={index}>
            <p>{result.text}</p>
            <p>Source: {result.metadata.source}</p>
          </div>
        ))}
      </div>
    </div>
  );
}

export default App;
